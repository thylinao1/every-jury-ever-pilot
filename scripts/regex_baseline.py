"""Steelmanned deterministic regex/heuristic baseline extractor for #every-jury-ever (v2).

Directly tests Jan Batzner's Nov 12 research question:
"Which judge fields are regex-extractable, which need an LLM, and which still
require human review or code inspection?"

Zero gold leakage and zero paper-ID branching: sees ONLY the paper's non-bibliography
PDF text, uses general domain patterns (prompt-section scoping, judge-role model cues,
+/-2-sentence temperature windows with non-judge exclusions, and prompt-scoped rationale
checks so Related Work does not clobber explicit prompt prohibitions), and outputs a
strictly schema-valid `EveryJuryEverPaperRecord` (v0.2.0).
"""

from __future__ import annotations

import re
from collections import Counter

from gold_loader import extract_model_tokens
from judge_schema import (
    AggregationSpec,
    AutomaticBaselineSpec,
    CalibrationSpec,
    EveryJuryEverPaperRecord,
    EvidenceSpan,
    ExpertBaselineSpec,
    GenerationArgs,
    InputPromptSpec,
    JudgeConfig,
    JudgeModelInfo,
    LlmScoringSetup,
    RubricSpec,
    ValidationSpec,
)
from pdf_context import PaperTextDoc, build_paper_context


def _find_evidence_snippet(pages: dict[int, str], pattern: str, field: str) -> EvidenceSpan | None:
    rx = re.compile(pattern, re.IGNORECASE)
    for pno in sorted(pages):
        m = rx.search(pages[pno])
        if m:
            start = max(0, m.start() - 60)
            end = min(len(pages[pno]), m.end() + 100)
            snippet = " ".join(pages[pno][start:end].split())
            if len(snippet) >= 10:
                return EvidenceSpan(
                    field=field,
                    page_number=pno,
                    location=f"Page {pno}",
                    quote=snippet,
                )
    return None


def _extract_judge_temperature(sentences: list[str], judge_idx: set[int], full_text: str) -> float | None:
    """Extract judge temperature from +/-2 sentence windows around judge sentences & decoding tables.

    Explicitly avoids non-judge traps (simulated user, essay/response generation, dataset construction,
    temperature scaling calibration) using general lexical filters.
    """
    non_judge_trap_re = re.compile(
        r"\b(?:simulated user|essay generation|dataset construction|candidate generation|"
        r"temperature scaling|temperature-scaled|temperature threshold|below\s+-\d|grpo|sft config)\b",
        re.I,
    )
    temp_val_re = re.compile(
        r"\b(?:temperature|temp)\b(?:\s+hyperparameter|\s+setting)?\s*(?:=|of|is|was|set to|to|:)?\s*"
        r"(zero|\d+(?:\.\d+)?)\b",
        re.I,
    )

    def _parse_num(tok: str) -> float | None:
        if tok.lower() == "zero":
            return 0.0
        val = float(tok)
        return val if 0.0 <= val <= 2.0 else None

    # Pass 1: exact judge sentences (highest precision)
    for i in sorted(judge_idx):
        s = sentences[i]
        if non_judge_trap_re.search(s):
            continue
        m = temp_val_re.search(s)
        if m:
            v = _parse_num(m.group(1))
            if v is not None:
                return v

    # Pass 2: +/-2 sentence neighborhood around judge mentions (catches adjacent decoding sentence)
    near_idx: set[int] = set()
    for i in judge_idx:
        for d in (-2, -1, 1, 2):
            if 0 <= i + d < len(sentences):
                near_idx.add(i + d)
    for i in sorted(near_idx - judge_idx):
        s = sentences[i]
        if non_judge_trap_re.search(s):
            continue
        # Only accept adjacent sentence if it talks about inference/decoding/judge/queries/all models
        if not re.search(r"\b(?:judge|judg|evaluat|infer|decod|quer|all models|reproducib|openrouter|vllm|api)\b", s, re.I):
            continue
        m = temp_val_re.search(s)
        if m:
            v = _parse_num(m.group(1))
            if v is not None:
                return v

    # Pass 3: structured hyperparameter table (e.g., 'Decoding hyperparameters... temperature ... 0 / 1.0')
    for m_tbl in re.finditer(
        r"(?:decoding hyperparameters|judge configuration|judge decoding hyperparameters|default\s+mt-bench)"
        r".{0,450}?\btemperature\b.{0,120}?\b(0(?:\.\d+)?|1(?:\.\d+)?)\b",
        full_text,
        re.I | re.S,
    ):
        if non_judge_trap_re.search(m_tbl.group(0)):
            continue
        v = _parse_num(m_tbl.group(1))
        if v is not None:
            return v
    return None


def extract_with_regex_baseline(doc: PaperTextDoc, paper_title: str = "", paper_url: str = "") -> EveryJuryEverPaperRecord:
    """Steelmanned deterministic regex extractor over non-bibliography paper text."""
    ctx_info = build_paper_context(doc, max_chars=250_000)
    kept_pages = {p: doc.pages[p] for p in ctx_info["pages_included"]}
    full_text = "\n\n".join(kept_pages[p] for p in sorted(kept_pages))
    low = full_text.lower()
    p1 = doc.pages.get(1, "").lower()

    # 1. paper_type: meta_eval vs application vs both from title/abstract/intro (page 1)
    meta_cues = (
        "llm-as-a-judge", "llm as a judge", "llm-as-judge", "llm-as-a-jury", "llm judge",
        "judge reliability", "judge bias", "position bias", "verifier brittleness",
        "judge panel", "judge-aware", "rubric artifacts", "evaluating llm judges",
        "multi-agent llm judge", "llm-as-judge aggregator",
    )
    meta_title_hits = sum(1 for k in meta_cues if k in p1[:1800])
    benchmark_cues = ("we introduce", "we present a benchmark", "new benchmark", "leaderboard", "bench:")
    app_hits = sum(1 for k in benchmark_cues if k in p1[:2000])
    if meta_title_hits >= 2 and app_hits == 0:
        paper_type = "meta_eval"
    elif meta_title_hits >= 2 and app_hits >= 1:
        paper_type = "both"
    elif meta_title_hits >= 1 and any(w in p1[:600] for w in ("judge", "jury", "verifier")):
        paper_type = "meta_eval"
    else:
        paper_type = "application"

    # 2. Segment sentences and locate judge-context and prompt-context windows
    sentences = re.split(r"(?<=[\.\!\?\n])\s+", full_text)
    judge_rx = re.compile(
        r"\b(?:judge|judges|judging|jury|juries|grader|verifier|llm-as-a-judge|llm evaluator|scoring model)\b",
        re.I,
    )
    prompt_rx = re.compile(
        r"\b(?:prompt|you are an|act as an|output format|reply with|respond with|return (?:only )?a? ?json|"
        r"rubric|scoring criteria|evaluation criteria|scoring guidelines|verdict)\b",
        re.I,
    )
    judge_idx = {i for i, s in enumerate(sentences) if judge_rx.search(s)}
    judge_sents = [sentences[i] for i in sorted(judge_idx)]
    # Prompt/eval neighborhood: judge sentences (+/-2) + prompt-block windows (+/-8 lines so full printed prompt boxes are included!)
    prompt_idx: set[int] = set(judge_idx)
    for i in judge_idx:
        for d in (-2, -1, 1, 2):
            if 0 <= i + d < len(sentences):
                prompt_idx.add(i + d)
    for i, s in enumerate(sentences):
        if prompt_rx.search(s):
            for d in range(-2, 9):
                if 0 <= i + d < len(sentences):
                    prompt_idx.add(i + d)
    prompt_sents = [sentences[i] for i in sorted(prompt_idx)]

    judge_blob = " ".join(judge_sents)
    judge_low = judge_blob.lower()
    prompt_low = " ".join(prompt_sents).lower()

    # 3. Extract candidate judge models with higher weight on explicit judge-role phrasing
    role_counts: Counter[str] = Counter()
    ctx_counts: Counter[str] = Counter()
    explicit_role_rx = re.compile(
        r"\b(?:as (?:the |an? )?(?:llm[- ])?(?:judge|verifier|grader|evaluator)|"
        r"judge(?:d|s)? (?:by|with|using)|judge model|jury (?:of|consists|includes)|"
        r"evaluat(?:e|ed|ing) (?:with|using) [a-z0-9\-]+ as)\b",
        re.I,
    )
    for s in judge_sents:
        toks = extract_model_tokens(s)
        is_role = bool(explicit_role_rx.search(s))
        for tok in toks:
            ctx_counts[tok] += 1
            if is_role:
                role_counts[tok] += 3
    combined_counts = Counter(ctx_counts)
    combined_counts.update(role_counts)
    if not combined_counts:
        for tok in extract_model_tokens(full_text):
            combined_counts[tok] += 1
    top_models = [m for m, _ in combined_counts.most_common(3)] or ["unknown"]

    # 4. labeling_type (search judge + prompt context)
    lab_counts = {
        "pairwise": len(
            re.findall(
                r"\b(?:pairwise|preference pair|a\s*>\s*b|\[\[a>b\]\]|better response|which response is better|"
                r"win\s*/\s*loss|head-to-head|comparative assessment)\b",
                prompt_low,
            )
        ),
        "binary": len(
            re.findall(
                r"\b(?:binary|yes\s*/\s*no|pass\s*/\s*fail|correct\s*/\s*incorrect|true\s*/\s*false|"
                r"verdict.{0,20}(?:true|false|yes|no))\b",
                prompt_low,
            )
        ),
        "absolute_score": len(
            re.findall(
                r"\b(?:pointwise|likert|absolute score|scale\s+of\s+[01]\s*(?:to|-|–)\s*(?:3|4|5|7|10|100)|"
                r"1\s*[-–to]+\s*5|1\s*[-–to]+\s*10|0\s*[-–to]+\s*3|0\s*[-–to]+\s*5|0\s*[-–to]+\s*100)\b",
                prompt_low,
            )
        ),
        "probability_or_logits": len(
            re.findall(r"\b(?:logit|log-prob|log-odds|token probabilit|comparison probabilit)\b", judge_low)
        ),
    }
    best_lab = max(lab_counts.items(), key=lambda kv: kv[1])
    labeling_type = best_lab[0] if best_lab[1] > 0 else "binary"

    # 5. is_multi_model_jury & uses_multi_call_aggregation
    multi_model_jury = bool(
        re.search(
            r"\b(?:llm-as-a-jury|jury of|panel of \d+|committee of|ensemble of judges|majority vote across|"
            r"unanimous|both judges agree|combine.{0,30}judges|aggregate.{0,30}judges)\b",
            judge_low,
        )
    )
    multi_call_agg = multi_model_jury or bool(
        re.search(
            r"\b(?:swapped|both orders|position swap|majority vote|median across|averaged across \d+|"
            r"repeated sampling|5 samples|multiple calls)\b",
            judge_low,
        )
    )
    panel_topology = (
        "multi_model_jury"
        if multi_model_jury
        else ("repeated_sampling_same_model" if multi_call_agg else "single_judge")
    )

    # 6. uses_examples (few-shot)
    has_few_shot = bool(re.search(r"\b(?:few-shot|in-context example|worked example|\d-shot)\b", prompt_low))
    has_zero_shot = bool(re.search(r"\bzero-shot\b", prompt_low))
    uses_examples = "yes" if (has_few_shot and not has_zero_shot) else "no"

    # 7. uses_reference_answers
    uses_ref = bool(
        re.search(
            r"\b(?:reference answer|gold answer|ground-truth answer|reference solution|correct answer is provided|"
            r"given the reference|gold solution)\b",
            prompt_low,
        )
    )
    no_ref = bool(re.search(r"\b(?:reference-free|without a reference|no reference answer)\b", prompt_low))
    uses_reference = "yes" if (uses_ref and not no_ref) else "no"

    # 8. uses_rubric (search prompt/evaluation context, NOT only narrow judge_sents!)
    uses_rubric = (
        "yes"
        if re.search(
            r"\b(?:rubric|scoring criteria|evaluation criteria|checklist|scoring guidelines|evaluation guidelines|"
            r"grading criteria|evaluation dimensions|level descriptions|natural-language assertions|"
            r"criteria:\s*\n|1\.\s*[a-z ]+:\s*.{10,80}2\.\s*[a-z ]+:)\b",
            prompt_low,
        )
        else "no"
    )

    # 9. has_validation
    has_validation = (
        "yes"
        if re.search(
            r"\b(?:cohen'?s?\s*kappa|fleiss|krippendorff|inter-annotator|human agreement|agreement with human|"
            r"spearman|pearson|kendall|icc|position bias|test-retest|ablation|unit test)\b",
            low,
        )
        else "no"
    )

    # 10. has_human_baseline
    has_human = bool(
        re.search(
            r"\b(?:human annotat|human rater|human expert|human judgment|human preference|agreement with human|"
            r"human-judge|judge-human|physician rater|native speaker|financial analyst|bilingual annotat|"
            r"professional linguist|human grader)\b",
            low,
        )
    )

    # 11. has_automatic_baseline
    has_auto = bool(
        re.search(
            r"\b(?:bleu|rouge|bertscore|meteor|comet|chrf|unit test|exact match|programmatic|"
            r"alternative judge|compared.{0,25}judges|other llm judges)\b",
            low,
        )
    )

    # 12. rationale (scoped strictly to prompt/judge blocks so Related Work doesn't override prohibitions!)
    forbid_hits = len(
        re.findall(
            r"\b(?:no explanation|no rationale|without (?:any )?explanation|do not explain|"
            r"do not (?:include|output|provide|add) (?:any )?(?:other |extra |additional )?(?:text|explanation|commentary|reasoning)|"
            r"forbids extra text|no extra text|no other text|"
            r"(?:only output|output only|respond (?:only )?with|reply with (?:exactly )?(?:one word|only)|return only)"
            r".{0,30}(?:yes|no|pass|fail|true|false|a|b|score|label|json|word|number|integer|success|failure)|"
            r"single token|single word|rationale forbidden|rationale excluded)\b",
            prompt_low,
        )
    )
    req_hits = len(
        re.findall(
            r"\b(?:explain your|provide (?:a )?(?:brief |short |concise )?(?:reason|explanation|rationale|justification)|"
            r"\"(?:rationale|explanation|reasoning|reason|justification|feedback)\"\s*:|"
            r"<(?:rationale|reasoning|explanation|think)>|step-by-step|chain-of-thought|"
            r"reasoning before|brief justification|written feedback|free-text (?:reasoning|explanation)|"
            r"first explain|begin your evaluation by|explain why)\b",
            prompt_low,
        )
    )
    explicit_mixed = bool(
        re.search(r"\b(?:with and without (?:cot|rationale|explanation)|variants? (?:with|without) rationale)\b", prompt_low)
    )
    if explicit_mixed:
        rationale = "mixed"
    elif forbid_hits > 0 and req_hits == 0:
        rationale = "forbidden"
    elif req_hits > 0 and forbid_hits == 0:
        rationale = "requested"
    elif forbid_hits > 0 and req_hits > 0:
        rationale = "forbidden" if forbid_hits >= req_hits else "requested"
    else:
        rationale = "not_stated"

    # 13. temperature extraction (+/-2 sentence judge window + decoding tables, excluding non-judge traps)
    temp_val = _extract_judge_temperature(sentences, judge_idx, full_text)

    # Build minimal evidence spans
    spans = []
    for pat, fld in [
        (r"judge|jury|grader|verifier", "llm_scoring_setups[0].task_description"),
        (r"rubric|criteria|checklist", "llm_scoring_setups[0].rubric"),
        (r"kappa|agreement|human", "llm_scoring_setups[0].expert_baseline"),
    ]:
        sp = _find_evidence_snippet(kept_pages, pat, fld)
        if sp is not None:
            spans.append(sp)

    judges = [
        JudgeConfig(
            model_info=JudgeModelInfo(name=m),
            generation_args=GenerationArgs(temperature=temp_val),
        )
        for m in top_models
    ]

    setup = LlmScoringSetup(
        setup_id="regex_primary_setup",
        judge_use="meta_evaluation" if paper_type == "meta_eval" else "evaluation",
        task_description="Steelmanned deterministic regex extraction of primary judge setup.",
        task_domain="not_extracted_by_regex",
        panel_topology=panel_topology,
        is_multi_model_jury=multi_model_jury,
        uses_multi_call_aggregation=multi_call_agg,
        is_jury=multi_model_jury,
        labeling_type=labeling_type,
        output_format="json" if "json" in prompt_low else "other",
        judges=judges,
        shared_input_prompt=InputPromptSpec(
            status="partial_or_schematic" if "appendix" in low else "not_reported",
            rationale=rationale,
            uses_few_shot_examples=uses_examples,
            uses_reference_answers=uses_reference,
        ),
        aggregation=AggregationSpec(
            method="majority_vote" if "majority vote" in judge_low else ("average" if multi_call_agg else "none"),
            over="judges" if multi_model_jury else ("orderings" if "swapped" in judge_low else "single_call"),
        ),
        rubric=RubricSpec(has_rubric=uses_rubric),
        calibration=CalibrationSpec(is_calibrated="not_reported"),
        validation=ValidationSpec(has_validation=has_validation),
        expert_baseline=ExpertBaselineSpec(status="reported" if has_human else "not_reported"),
        automatic_baseline=AutomaticBaselineSpec(status="reported" if has_auto else "not_reported"),
    )

    return EveryJuryEverPaperRecord(
        paper_id=f"P{doc.paper_id}",
        paper_title=paper_title or f"Paper P{doc.paper_id}",
        paper_url=paper_url or None,
        paper_type=paper_type,
        total_judge_setups_in_paper=1,
        llm_scoring_setups=[setup],
        evidence=spans,
        extraction_notes="Steelmanned deterministic regex baseline v2 (no LLM calls).",
    )
