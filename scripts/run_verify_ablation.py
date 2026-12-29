"""Pure causal Stage-2 deterministic-audit verification ablation on frozen Stage-1 JSONs.

Takes exact saved Stage-1 checkpoints (e.g. `results/runs/qwen4_35b/P*.json`), runs deterministic
local quote verification (`verify_evidence_spans`), and invokes ONE bounded Stage-2 verification
call per paper (zero gold leakage!) saving to `results/runs/<src>_verify/P*.json`.

Reusing exact frozen Stage-1 records eliminates Stage-1 variance from the paired comparison.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "schema"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_metrics import verify_evidence_spans
from judge_schema import EveryJuryEverPaperRecord
from pdf_context import build_paper_context, load_text_cache
from pilot_extract_and_eval import (
    MODEL_CONFIGS,
    VERIFY_SYSTEM_PROMPT,
    _call_chat_with_backoff,
    _extract_json_blob,
    _post_fix_common_schema_slips,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-dir", required=True, help="Directory with frozen Stage-1 P*.json files.")
    parser.add_argument("--model", required=True, help="OpenAI-compatible model ID for Stage-2 verification.")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if os.environ.get("OPENAI_BASE_URL"):
        base_url = os.environ["OPENAI_BASE_URL"]
        api_key = os.environ.get("OPENAI_API_KEY", "")
    else:
        base_url = os.environ.get("SOCLAAS_BASE_URL", "")
        api_key = os.environ.get("SOCLAAS_API_KEY", "")
    if not base_url or not api_key or "ai-know" in base_url.lower():
        raise SystemExit("Valid OPENAI_BASE_URL / OPENAI_API_KEY (or SOCLAAS_BASE_URL / SOCLAAS_API_KEY) required.")

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=240.0)
    docs = load_text_cache(ROOT / "data" / "paper_texts_cache.jsonl")
    src_dir = Path(args.stage1_dir)
    dst_dir = src_dir.parent / f"{src_dir.name}_verify"
    dst_dir.mkdir(parents=True, exist_ok=True)

    cfg = MODEL_CONFIGS.get(args.model, {"max_chars": 200_000, "max_tokens": 8192, "extra_kwargs": {}})
    files = sorted(src_dir.glob("P*.json"), key=lambda p: int(p.stem.lstrip("P")))
    todo = [f for f in files if not (dst_dir / f.name).exists()]
    print(f"Stage-2 verify ablation: {len(todo)}/{len(files)} papers -> {dst_dir}", flush=True)

    def _work(src_file: Path) -> tuple[str, dict[str, Any]]:
        s1 = json.loads(src_file.read_text())
        pid = src_file.stem.lstrip("P")
        doc = docs[pid]
        ctx_info = build_paper_context(doc, max_chars=cfg["max_chars"])
        t0 = time.time()

        if not s1.get("schema_valid") or not s1.get("record"):
            (dst_dir / src_file.name).write_text(json.dumps(s1, indent=2) + "\n")
            return pid, s1

        s1_rec = EveryJuryEverPaperRecord.model_validate(s1["record"])
        s1_audit = verify_evidence_spans(s1_rec, doc.pages)
        unverified = [d for d in s1_audit["details"] if not d["verified_on_cited_page"]]

        audit_note = {
            "stage1_n_spans": s1_audit["n_spans"],
            "stage1_verified_on_cited_page": s1_audit["n_verified_on_page"],
            "stage1_verified_in_doc": s1_audit["n_verified_in_doc"],
            "unverified_or_wrong_page_quotes": unverified,
            "instruction": (
                "Check all extracted fields against the full paper text. Pay special attention to: "
                "(1) paper_type (meta_eval vs application vs both), "
                "(2) panel_topology and is_multi_model_jury vs uses_multi_call_aggregation, "
                "(3) whether all distinct judge setups were captured, "
                "(4) judge models vs evaluated systems, "
                "(5) uses_few_shot_examples, uses_reference_answers, rubric.has_rubric, expert_baseline, automatic_baseline, rationale, "
                "(6) fixing any evidence quote whose integer page_number (matching === [PAGE k / N] ===) failed verification."
            ),
        }

        v_user = (
            f"Paper ID: P{pid}\n"
            f"STAGE-1 EXTRACTED JSON:\n{json.dumps(s1_rec.model_dump(), indent=2)}\n\n"
            f"DETERMINISTIC LOCAL AUDIT REPORT:\n{json.dumps(audit_note, indent=2)}\n\n"
            f"PAPER TEXT (NON-BIBLIOGRAPHY PAGES):\n{ctx_info['context']}"
        )

        usage = dict(s1.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0})
        verify_changed = False
        err = None
        final_rec = s1_rec
        served_model = s1.get("served_model_id")
        v_rescues: dict[str, int] = {}

        try:
            resp = _call_chat_with_backoff(
                client,
                args.model,
                [{"role": "system", "content": VERIFY_SYSTEM_PROMPT}, {"role": "user", "content": v_user}],
                cfg["max_tokens"],
                cfg["extra_kwargs"],
            )
            served_model = getattr(resp, "model", served_model)
            if getattr(resp, "usage", None):
                usage["prompt_tokens"] = int(usage.get("prompt_tokens", 0)) + int(resp.usage.prompt_tokens or 0)
                usage["completion_tokens"] = int(usage.get("completion_tokens", 0)) + int(resp.usage.completion_tokens or 0)
            v_raw = (resp.choices[0].message.content or "").strip()
            v_parsed, v_rescues = _post_fix_common_schema_slips(json.loads(_extract_json_blob(v_raw)))
            v_rec = EveryJuryEverPaperRecord.model_validate(v_parsed)
            verify_changed = (v_rec.model_dump() != s1_rec.model_dump())
            final_rec = v_rec
        except Exception as e:
            err = f"verify_fallback_kept_stage1: {str(e)[:280]}"

        final_audit = verify_evidence_spans(final_rec, doc.pages)
        out = {
            **s1,
            "served_model_id": served_model,
            "verify_pass": True,
            "verify_ran": True,
            "verify_changed": verify_changed,
            "schema_rescue_counts": v_rescues,
            "elapsed_s": round(float(s1.get("elapsed_s") or 0.0) + (time.time() - t0), 2),
            "usage": usage,
            "error": err,
            "stage1_evidence_audit": s1_audit,
            "evidence_audit": final_audit,
            "record": final_rec.model_dump(),
        }
        (dst_dir / src_file.name).write_text(json.dumps(out, indent=2) + "\n")
        return pid, out

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(_work, f): f for f in todo}
        for fut in concurrent.futures.as_completed(futs):
            pid, res = fut.result()
            s1q = (res.get("stage1_evidence_audit") or {})
            s2q = (res.get("evidence_audit") or {})
            print(
                f"  [verify] P{pid:2s} changed={str(res['verify_changed']):5s} "
                f"quotes: {s1q.get('n_verified_on_page',0)}/{s1q.get('n_spans',0)} -> "
                f"{s2q.get('n_verified_on_page',0)}/{s2q.get('n_spans',0)}"
                f"{' (FALLBACK)' if res.get('error') else ''}",
                flush=True,
            )


if __name__ == "__main__":
    main()
