"""Multi-model open-weight LLM-judge extraction runner for EvalEval #every-jury-ever.

Zero gold leakage: extractors ONLY receive frozen non-bibliography PDF text from
`data/paper_texts_cache.jsonl` (never any cell from `data/pilot_annotations.csv`).
Runs on any OpenAI-compatible inference endpoint (`$OPENAI_BASE_URL` / `$OPENAI_API_KEY`)
with per-model thinking-mode hygiene, resumable per-paper checkpoints, deterministic local
quote verification, and an optional Stage-2 quote-verification & repair pass.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI, RateLimitError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "schema"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_metrics import verify_evidence_spans
from gold_loader import load_gold_rows
from judge_schema import EveryJuryEverPaperRecord
from pdf_context import PaperTextDoc, build_paper_context, load_text_cache
from regex_baseline import extract_with_regex_baseline

# Verified open-weight model presets for OpenAI-compatible vLLM / inference endpoints
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "qwen4:35b": {
        "max_chars": 200_000,
        "max_tokens": 8192,
        "extra_kwargs": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    },
    "deepseek-v4.1-flash": {
        "max_chars": 200_000,
        "max_tokens": 8192,
        "extra_kwargs": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    },
    "gpt-oss-120b": {
        # 131k token context; always emits brief reasoning -> reserve extra max_tokens
        "max_chars": 180_000,
        "max_tokens": 10000,
        "extra_kwargs": {"reasoning_effort": "low"},
    },
    "qwen3.8:27b": {
        "max_chars": 180_000,
        "max_tokens": 8192,
        "extra_kwargs": {},
    },
    "glm-5.3-flash": {
        "max_chars": 200_000,
        "max_tokens": 16384,
        "extra_kwargs": {"reasoning_effort": "low"},
    },
}

SYSTEM_PROMPT = """You are a rigorous scientific metadata extractor for the EvalEval Coalition (#every-jury-ever).
Given the non-bibliography pages of a research paper PDF, extract ALL distinct LLM-as-a-judge / LLM-as-a-jury evaluation setups into a single strict JSON object matching the exact JSON Schema provided.

CRITICAL RULES:
1. Extract ONLY facts explicitly stated in the paper text. NEVER invent temperatures, snapshot versions, prompt text, or human-annotator counts absent from the paper — use null or "not_reported".
2. Classify `paper_type` strictly:
   - "meta_eval": the paper primarily studies, audits, benchmarks, or improves LLM judges/verifiers/aggregators themselves.
   - "application": the paper primarily introduces a benchmark, model, or task and uses an LLM judge to evaluate systems or filter/reward data.
   - "both": ONLY when the paper explicitly has BOTH a major benchmark/application contribution AND a substantial dedicated meta-evaluation study of judges. Do NOT default to "both".
3. Distinguish `panel_topology`, `is_multi_model_jury`, `uses_multi_call_aggregation`, and `is_jury` strictly:
   - "single_judge": 1 judge model, 1 call per item -> is_multi_model_jury=false, is_jury=false, uses_multi_call_aggregation=false.
   - "repeated_sampling_same_model": 1 model called multiple times (e.g., 5 samples, 2 order-swapped A/B calls, multiple rubric/rule prompts) and aggregated -> is_multi_model_jury=false, is_jury=false, uses_multi_call_aggregation=true.
   - "multi_model_jury": >=2 DISTINCT judge models aggregated together into a combined verdict (majority vote, unanimous agreement, weighted average, median, learned aggregator) -> is_multi_model_jury=true, is_jury=true, uses_multi_call_aggregation=true.
   - "multi_agent_deliberation": debate/group-chat judges discussing before producing a verdict -> is_multi_model_jury=true ONLY if >=2 distinct models deliberate, else false; is_jury MUST equal is_multi_model_jury.
   - "multi_judge_comparison": >=2 judge models evaluated SEPARATELY / compared against each other rather than aggregated -> is_multi_model_jury=false, is_jury=false (set uses_multi_call_aggregation=true ONLY if each judge does repeated/order-swapped calls averaged per item).
   - "chained_or_hierarchical": multi-stage or fallback judge pipeline (e.g., rubric grader + hack grader) -> is_multi_model_jury=false, is_jury=false.
   - "round_robin_panel": rotating judges where each item is scored by 1 judge -> is_multi_model_jury=false, is_jury=false.
   INVARIANT: `is_jury` MUST ALWAYS equal `is_multi_model_jury`.
4. List ONLY the actual JUDGE model(s) in `judges` — NEVER list the evaluated candidate models/systems being judged, nor cited models from Related Work!
5. If a paper has MULTIPLE distinct LLM judge setups (e.g., pairwise vs pointwise, main evaluator vs hack/safety grader, single judge vs jury committee, benchmark metric vs RL reward), include EACH distinct primary setup in `llm_scoring_setups` with the MAIN setup FIRST, and set `total_judge_setups_in_paper >= len(llm_scoring_setups)`.
6. For `shared_input_prompt`:
   - `rationale`: "requested" if prompt asks for CoT/reasoning/explanation, "forbidden" if prompt restricts output to label/JSON/token/number only with no explanation, "mixed" if variants differ, else "not_stated".
   - `uses_few_shot_examples`: "yes" ONLY if worked input-output grading examples are placed in the judge prompt (NOT merely an output JSON format template); otherwise "no" (or "not_reported" if prompt is absent/unclear).
   - `uses_reference_answers`: "yes" if gold/reference answers or reference solutions are given to the judge (NOT when the judge generates its own reference, nor when candidate responses are merely compared pairwise).
7. For `rubric.has_rubric`: "yes" if explicit scoring criteria, checklist, scale anchors, or rule definitions guide the judge; "no" if the prompt asks only a bare holistic question (e.g., "which response is better?" / "is it equivalent?").
8. For `expert_baseline`: set `status="reported"` ONLY when human ratings/annotations are compared against the LLM judge (or serve as ground truth for judge evaluation). Set `human_human_agreement="not_reported"` unless inter-annotator agreement is explicitly given.
9. For `automatic_baseline`: set `status="reported"` when the judge is compared against alternative LLM judges, a jury, programmatic/unit-test verifiers, or lexical/embedding metrics (BLEU, ROUGE, BERTScore, COMET, etc.).
10. Keep JSON CONCISE so output never truncates:
   - Leave `shared_input_prompt.template_text` and `system_prompt` as `null` (record where the prompt appears in `source_ref`, e.g., `"Appendix K, p. 27"`, instead of pasting multi-page prompt text).
   - Extract up to 4 distinct primary judge setups in `llm_scoring_setups` (setting `total_judge_setups_in_paper` to the full count mentioned). When a meta-eval compares >8 judge models under identical settings, list up to 8 key judge models in `judges` and summarize the rest in `additional_details`.
   - Include 4-6 SHORT VERBATIM quotes (8-28 words each) copied EXACTLY from the paper text in `evidence`, ALWAYS setting integer `page_number` to match the `=== [PAGE k / N] ===` header!
11. Output ONLY valid JSON conforming strictly to the schema — no markdown fences, no commentary."""


VERIFY_SYSTEM_PROMPT = """You are an independent scientific extraction verifier for EvalEval (#every-jury-ever).
You are given:
1. A paper's non-bibliography pages.
2. A Stage-1 extracted JSON record.
3. A deterministic local audit report showing which evidence quotes failed verbatim verification and any suspicious patterns.

Your job:
- Audit EVERY field of the Stage-1 JSON directly against the paper text (checking paper_type, distinct judge setups, judge models vs evaluated systems, labeling_type, panel_topology/is_multi_model_jury/uses_multi_call_aggregation, few-shot examples, reference answers, rubric, validation, expert_baseline, automatic_baseline, rationale).
- Fix ANY unsupported, hallucinated, or misclassified field AND replace every unverified evidence quote with an EXACT verbatim substring from the cited `[PAGE k / N]`.
- Keep all schema invariants strictly valid (`is_jury == is_multi_model_jury`, `total_judge_setups_in_paper >= len(llm_scoring_setups)`).
- Output ONLY the corrected strict JSON object."""


def slugify_model(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model).strip("_")


def _extract_json_blob(raw_content: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return m.group(0) if m else cleaned


def _post_fix_common_schema_slips(parsed: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Deterministically enforce mechanical consistency before Pydantic validation and return exact rescue counts."""
    rescues: dict[str, int] = {
        "total_setups_bumped": 0,
        "topology_jury_synced": 0,
        "is_jury_synced": 0,
        "unreadable_rate_fixed": 0,
        "short_quotes_dropped": 0,
    }
    setups = parsed.get("llm_scoring_setups")
    if isinstance(setups, list):
        if parsed.get("total_judge_setups_in_paper") is not None and parsed["total_judge_setups_in_paper"] < len(setups):
            parsed["total_judge_setups_in_paper"] = len(setups)
            rescues["total_setups_bumped"] += 1
        for s in setups:
            if not isinstance(s, dict):
                continue
            topo = s.get("panel_topology")
            if topo == "multi_model_jury":
                if s.get("is_multi_model_jury") is not True or s.get("uses_multi_call_aggregation") is not True:
                    rescues["topology_jury_synced"] += 1
                s["is_multi_model_jury"] = True
                s["uses_multi_call_aggregation"] = True
            elif topo in ("single_judge", "multi_judge_comparison", "round_robin_panel"):
                if s.get("is_multi_model_jury") is True:
                    rescues["topology_jury_synced"] += 1
                s["is_multi_model_jury"] = False
            if "is_multi_model_jury" in s:
                want = bool(s["is_multi_model_jury"])
                if s.get("is_jury") != want:
                    rescues["is_jury_synced"] += 1
                s["is_jury"] = want
            # Clean unreadable rate rounding edge cases
            for j in s.get("judges") or []:
                uv = j.get("unreadable_verdicts") if isinstance(j, dict) else None
                if isinstance(uv, dict) and uv.get("count") is not None and uv.get("total_calls"):
                    if uv["count"] > uv["total_calls"]:
                        uv["total_calls"] = None
                        rescues["unreadable_rate_fixed"] += 1
                    else:
                        new_rate = round(float(uv["count"]) / float(uv["total_calls"]), 6)
                        if uv.get("rate") != new_rate:
                            rescues["unreadable_rate_fixed"] += 1
                        uv["rate"] = new_rate
    if isinstance(parsed.get("evidence"), list):
        kept = [
            e for e in parsed["evidence"]
            if isinstance(e, dict) and isinstance(e.get("quote"), str) and len(e["quote"].strip()) >= 5
        ]
        dropped = len(parsed["evidence"]) - len(kept)
        if dropped > 0:
            rescues["short_quotes_dropped"] += dropped
        parsed["evidence"] = kept
    return parsed, rescues


def _call_chat_with_backoff(
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    extra_kwargs: dict[str, Any],
) -> Any:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        **extra_kwargs,
    }
    for retry in range(4):
        try:
            try:
                return client.chat.completions.create(**kwargs, response_format={"type": "json_object"})
            except BadRequestError:
                return client.chat.completions.create(**kwargs)
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            if retry == 3:
                raise
            wait = 2.5 * (2**retry)
            print(f"    [retry {retry+1}] {model} transient error: {str(e)[:90]} -> sleeping {wait:.1f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("Unreachable backoff exit")


def run_llm_extraction(
    client: OpenAI,
    model: str,
    doc: PaperTextDoc,
    paper_url: str,
    schema_str: str,
    *,
    verify_pass: bool = False,
) -> dict[str, Any]:
    cfg = MODEL_CONFIGS.get(model, {"max_chars": 140_000, "max_tokens": 5500, "extra_kwargs": {}})
    ctx_info = build_paper_context(doc, max_chars=cfg["max_chars"])

    user_msg = (
        f"Paper ID: P{doc.paper_id}\n"
        f"Paper URL: {paper_url}\n\n"
        f"TARGET JSON SCHEMA:\n{schema_str}\n\n"
        f"PAPER TEXT (NON-BIBLIOGRAPHY PAGES):\n{ctx_info['context']}"
    )

    t0 = time.time()
    last_err: str | None = None
    raw_content = ""
    rec: EveryJuryEverPaperRecord | None = None
    served_model: str | None = None
    finish_reason: str | None = None
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0}
    attempts = 0
    schema_rescue_counts: dict[str, int] = {}

    for attempt in range(1, 3):
        attempts = attempt
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        if attempt == 2 and last_err:
            messages.append({"role": "assistant", "content": raw_content[:6000]})
            messages.append({
                "role": "user",
                "content": (
                    f"Your previous JSON failed Pydantic validation with:\n{last_err}\n\n"
                    "Return ONLY a corrected, strictly valid JSON object matching the schema."
                ),
            })

        try:
            resp = _call_chat_with_backoff(client, model, messages, cfg["max_tokens"], cfg["extra_kwargs"])
            served_model = getattr(resp, "model", None)
            choice = resp.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            raw_content = (choice.message.content or "").strip()
            if getattr(resp, "usage", None):
                usage_total["prompt_tokens"] += int(resp.usage.prompt_tokens or 0)
                usage_total["completion_tokens"] += int(resp.usage.completion_tokens or 0)

            cleaned = _extract_json_blob(raw_content)
            parsed = json.loads(cleaned)
            parsed, schema_rescue_counts = _post_fix_common_schema_slips(parsed)
            rec = EveryJuryEverPaperRecord.model_validate(parsed)
            last_err = None
            break
        except Exception as e:
            last_err = str(e)[:1500]

    stage1_quote_audit = verify_evidence_spans(rec, doc.pages) if rec is not None else None
    verify_ran = False
    verify_changed = False

    if verify_pass and rec is not None:
        verify_ran = True
        unverified = [
            d for d in (stage1_quote_audit or {}).get("details", []) if not d["verified_on_cited_page"]
        ]
        audit_note = {
            "stage1_n_spans": (stage1_quote_audit or {}).get("n_spans", 0),
            "stage1_verified_on_page": (stage1_quote_audit or {}).get("n_verified_on_page", 0),
            "unverified_quotes": unverified,
            "n_setups_extracted": len(rec.llm_scoring_setups),
        }
        v_user = (
            f"Paper ID: P{doc.paper_id}\n"
            f"STAGE-1 EXTRACTED JSON:\n{json.dumps(rec.model_dump(), indent=2)}\n\n"
            f"DETERMINISTIC LOCAL AUDIT REPORT:\n{json.dumps(audit_note, indent=2)}\n\n"
            f"PAPER TEXT (NON-BIBLIOGRAPHY PAGES):\n{ctx_info['context']}"
        )
        try:
            v_resp = _call_chat_with_backoff(
                client,
                model,
                [{"role": "system", "content": VERIFY_SYSTEM_PROMPT}, {"role": "user", "content": v_user}],
                cfg["max_tokens"],
                cfg["extra_kwargs"],
            )
            if getattr(v_resp, "usage", None):
                usage_total["prompt_tokens"] += int(v_resp.usage.prompt_tokens or 0)
                usage_total["completion_tokens"] += int(v_resp.usage.completion_tokens or 0)
            v_raw = (v_resp.choices[0].message.content or "").strip()
            v_parsed, v_rescues = _post_fix_common_schema_slips(json.loads(_extract_json_blob(v_raw)))
            v_rec = EveryJuryEverPaperRecord.model_validate(v_parsed)
            schema_rescue_counts = v_rescues
            verify_changed = (v_rec.model_dump() != rec.model_dump())
            rec = v_rec
        except Exception as e:
            # Fail safe: preserve valid Stage-1 record and record verify error
            last_err = f"verify_pass_fallback: {str(e)[:300]}"

    final_quote_audit = verify_evidence_spans(rec, doc.pages) if rec is not None else None
    elapsed_s = round(time.time() - t0, 2)

    return {
        "paper_id": f"P{doc.paper_id}",
        "requested_model": model,
        "served_model_id": served_model,
        "verify_pass": verify_pass,
        "verify_ran": verify_ran,
        "verify_changed": verify_changed,
        "schema_valid": rec is not None,
        "schema_rescue_counts": schema_rescue_counts,
        "attempts": attempts,
        "finish_reason": finish_reason,
        "elapsed_s": elapsed_s,
        "usage": usage_total,
        "error": last_err,
        "pdf_meta": {k: v for k, v in ctx_info.items() if k != "context"},
        "stage1_evidence_audit": stage1_quote_audit,
        "evidence_audit": final_quote_audit,
        "record": rec.model_dump() if rec is not None else None,
        "raw_preview": None if rec is not None else raw_content[:600],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run #every-jury-ever automated extraction benchmark.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["regex", "qwen4:35b", "deepseek-v4.1-flash", "gpt-oss-120b"],
        help="Models to benchmark ('regex' for deterministic baseline, or OpenAI-compatible model IDs).",
    )
    parser.add_argument("--verify-pass", action="store_true", help="Enable Stage-2 deterministic-audit verification pass.")
    parser.add_argument("--papers", nargs="*", default=None, help="Optional subset of numeric paper IDs.")
    parser.add_argument("--workers", type=int, default=2, help="Max concurrent requests.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing per-paper checkpoints.")
    args = parser.parse_args()

    cache_path = ROOT / "data" / "paper_texts_cache.jsonl"
    docs = load_text_cache(cache_path)
    if not docs:
        raise SystemExit(f"Empty or missing text cache at {cache_path}. Run scripts/build_corpus_cache.py first.")

    gold = load_gold_rows(ROOT / "data" / "pilot_annotations.csv")
    paper_ids = args.papers if args.papers else sorted(docs.keys(), key=lambda x: int(x))
    paper_ids = [p for p in paper_ids if p in docs and p in gold]
    print(f"Benchmark corpus: {len(paper_ids)} papers ({sum(len(gold[p]) for p in paper_ids)} gold judge setups)", flush=True)

    schema_str = json.dumps(EveryJuryEverPaperRecord.model_json_schema())

    if os.environ.get("OPENAI_BASE_URL"):
        base_url = os.environ["OPENAI_BASE_URL"]
        api_key = os.environ.get("OPENAI_API_KEY", "")
    else:
        base_url = os.environ.get("SOCLAAS_BASE_URL", "")
        api_key = os.environ.get("SOCLAAS_API_KEY", "")
    if any(m != "regex" for m in args.models):
        if not base_url or not api_key:
            raise SystemExit("OPENAI_BASE_URL / OPENAI_API_KEY (or SOCLAAS_BASE_URL / SOCLAAS_API_KEY) must be set for LLM runs.")
        if "ai-know" in base_url.lower():
            raise SystemExit("Blocked endpoint configured in base_url.")

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=240.0) if base_url and api_key else None

    for model in args.models:
        run_tag = f"{slugify_model(model)}{'_verify' if (args.verify_pass and model != 'regex') else ''}"
        out_dir = ROOT / "results" / "runs" / run_tag
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== RUNNING {run_tag} ({len(paper_ids)} papers) ===", flush=True)

        if model == "regex":
            for pid in paper_ids:
                out_file = out_dir / f"P{pid}.json"
                if out_file.exists() and not args.force:
                    continue
                t0 = time.time()
                doc = docs[pid]
                rec = extract_with_regex_baseline(doc, paper_title=gold[pid][0].title, paper_url=gold[pid][0].url)
                q_audit = verify_evidence_spans(rec, doc.pages)
                payload = {
                    "paper_id": f"P{pid}",
                    "requested_model": "regex_baseline",
                    "served_model_id": "regex_baseline_v2",
                    "verify_pass": False,
                    "schema_valid": True,
                    "schema_rescue_counts": {},
                    "attempts": 1,
                    "finish_reason": "deterministic",
                    "elapsed_s": round(time.time() - t0, 4),
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0},
                    "error": None,
                    "pdf_meta": {k: v for k, v in build_paper_context(doc, max_chars=250_000).items() if k != "context"},
                    "evidence_audit": q_audit,
                    "record": rec.model_dump(),
                }
                out_file.write_text(json.dumps(payload, indent=2) + "\n")
            print(f"  Completed deterministic regex baseline -> {out_dir}", flush=True)
            continue

        assert client is not None
        todo = [pid for pid in paper_ids if args.force or not (out_dir / f"P{pid}.json").exists()]
        if not todo:
            print(f"  All {len(paper_ids)} checkpoints already exist in {out_dir}", flush=True)
            continue

        def _worker(pid: str) -> tuple[str, dict[str, Any]]:
            doc = docs[pid]
            res = run_llm_extraction(
                client, model, doc, gold[pid][0].url, schema_str, verify_pass=args.verify_pass
            )
            (out_dir / f"P{pid}.json").write_text(json.dumps(res, indent=2) + "\n")
            return pid, res

        n_ok = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {pool.submit(_worker, pid): pid for pid in todo}
            for fut in concurrent.futures.as_completed(futs):
                pid, res = fut.result()
                if res["schema_valid"]:
                    n_ok += 1
                    ev_a = res["evidence_audit"] or {}
                    n_set = len((res["record"] or {}).get("llm_scoring_setups", []))
                    print(
                        f"  [{run_tag}] P{pid:2s} OK ({res['elapsed_s']:5.1f}s, att={res['attempts']}, "
                        f"setups={n_set}/{len(gold[pid])}, quotes={ev_a.get('n_verified_on_page',0)}/{ev_a.get('n_spans',0)})",
                        flush=True,
                    )
                else:
                    print(
                        f"  [{run_tag}] P{pid:2s} FAIL ({res['elapsed_s']:5.1f}s, finish={res['finish_reason']}): "
                        f"{(res['error'] or '')[:140]}",
                        flush=True,
                    )
        print(f"  Finished {run_tag}: {n_ok}/{len(todo)} newly valid", flush=True)


if __name__ == "__main__":
    main()
