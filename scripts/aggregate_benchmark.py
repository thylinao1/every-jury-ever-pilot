"""Aggregate multi-model #every-jury-ever benchmark results with paper-clustered rigor.

Computes in strict float64 and persists 100% deterministically into `results/benchmark_summary.json`:
1. Paper-clustered primary accuracy (`N = 32` independent papers): ratio estimator, macro paper
   mean/median/min/max, cluster SE, within-paper variance design effect (DEFF), exact Student-t
   95% CI (`df = N - 1`), and deterministic 10,000-draw paper-cluster bootstrap 95% CI (plus
   secondary naive cell-pooled Wilson CI explicitly marked as anti-conservative).
2. Paper-clustered paired model comparisons (`N = 32`): paired paper-level Student-t test,
   20,000-draw sign-flip permutation test, cluster bootstrap 95% CI, and Holm-Bonferroni &
   Holm-Sidak FWER adjustments (within-family and across all primary pairs), PLUS paper-clustered
   paired tests on cited-page verbatim quote verification!
3. Zero survivorship bias: failed extractions (`schema_valid=False`) are scored `False` strictly
   on evaluable gold fields (never inflating denominators on missing gold cells), included with
   `0.0` in `setup_detection` and `judge_models` P/R/F1, included in `macro_f1`/`kappa`/`AC1`
   and `stratified`, and both `all_matched_setups_accuracy` AND `all_gold_setups_accuracy`
   (penalizing unmatched gold setups) are reported.
4. Composite `labeling_type` alignment in `macro_f1`/`cohens_kappa`/`gwets_ac1` so matched
   composite gold labels are never falsely penalized.
5. Reproducible PDF-verified 32-paper temperature audit across all models.
6. Symmetric, model-agnostic, PDF-verified 3-way error taxonomy across all models.
7. Sensitivity & confounder diagnostics: primary-fallback vs strict unmatched=False, setup
   matching threshold sweep (`w in {1.0, 1.5, 2.0, 2.5}`), per-annotator accuracy heterogeneity,
   32-vs-15 corpus selection bias (with exact two-sided Fisher p-values), and 47-paper
   post-stratified generalization bounds.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "schema"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_metrics import (
    bonett_price_paired_diff_ci,
    clopper_pearson_ci,
    cohens_kappa,
    evaluate_paper_full,
    fisher_exact_two_sided,
    gwets_ac1,
    holm_bonferroni_adjust,
    macro_f1,
    match_setups_bipartite,
    mcnemar_exact_pvalue,
    paper_cluster_paired_test,
    paper_cluster_ratio_ci,
    sidak_adjust,
    wilson_ci,
)
from gold_loader import GoldSetupRow, is_code_sourced_cell, load_gold_rows
from judge_schema import EveryJuryEverPaperRecord
from pdf_context import load_text_cache

CORE_FIELDS = [
    "paper_type",
    "labeling_type",
    "is_jury_strict",
    "is_jury_broad",
    "uses_examples",
    "uses_reference_answers",
    "uses_rubric",
    "has_validation",
    "has_human_baseline",
    "has_automatic_baseline",
    "rationale",
    "judge_models",
]
CORE_11_FIELDS = [f for f in CORE_FIELDS if f != "is_jury_broad"]
CORE_10_CAT_FIELDS = [f for f in CORE_11_FIELDS if f != "judge_models"]

# 100% raw-PDF-verified judge temperature ground truth across all 32 cached papers.
# Each entry records:
#   pdf_temp: float | None (exact PDF-stated primary/main judge temperature, or None if absent from PDF)
#   in_gold_csv: bool (whether pilot_annotations.csv Model(s) cell stated the judge temperature)
#   category: "pdf_and_csv" | "pdf_only_sheet_omission" | "code_only" | "non_judge_temp_trap" | "not_reported"
#   source_note: exact PDF page/table citation verified against the raw PDFs
PDF_VERIFIED_JUDGE_TEMPS: dict[str, dict[str, Any]] = {
    "1": {"pdf_temp": None, "in_gold_csv": True, "category": "code_only", "source_note": "config.yaml only; 0 PDF temp hits"},
    "2": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.4 default temperature is 0 (sweep {0.0,0.3,0.6,1.0})"},
    "3": {"pdf_temp": 0.7, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "pp.4-5 temperature of 0.7"},
    "4": {"pdf_temp": 0.0, "in_gold_csv": False, "category": "pdf_only_sheet_omission", "source_note": "p.15 Table 5 Gemini-3-Flash-Preview pairwise overlap temperature=0.0"},
    "5": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "0 PDF temp hits (run.py default 0.6 in GitHub repo)"},
    "6": {"pdf_temp": 1.0, "in_gold_csv": False, "category": "pdf_only_sheet_omission", "source_note": "p.7 Table 1 Decoding hyperparameters used for all model queries: temperature=1.0"},
    "7": {"pdf_temp": 0.0, "in_gold_csv": False, "category": "pdf_only_sheet_omission", "source_note": "p.1, p.13, p.17 Table 9 primary Ts=0 (plus 3-temp sweep)"},
    "8": {"pdf_temp": None, "in_gold_csv": False, "category": "non_judge_temp_trap", "source_note": "p.22 temperature 0.0 is for evaluated models; judge temp not stated"},
    "9": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.5 top-p=1 and temperature to 0"},
    "10": {"pdf_temp": 1.2, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.7 pairwise judge temperature hyperparameter 1.2"},
    "11": {"pdf_temp": None, "in_gold_csv": False, "category": "non_judge_temp_trap", "source_note": "p.5/17 T=0.2 is for evaluated legal models; GPT-4o judge temp not stated"},
    "12": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "0 PDF temp hits"},
    "13": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "pp.1-2 temperature zero"},
    "14": {"pdf_temp": None, "in_gold_csv": True, "category": "code_only", "source_note": "tau2-bench code only; PDF p.15 temperature 0 is for simulated user (trap)"},
    "15": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "0 PDF temp hits"},
    "16": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "PDF mentions temperature scaling calibration only; no decoding temp"},
    "17": {"pdf_temp": 0.0, "in_gold_csv": False, "category": "pdf_only_sheet_omission", "source_note": "p.13 Table 7 MT-Bench default judge temperature=0"},
    "19": {"pdf_temp": None, "in_gold_csv": True, "category": "code_only", "source_note": "eval.py L55 only; 0 PDF temp hits"},
    "20": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "No decoding temp (p.17 mentions physical chemistry temperature only)"},
    "21": {"pdf_temp": 0.0, "in_gold_csv": False, "category": "pdf_only_sheet_omission", "source_note": "p.3 All models accessed through OpenRouter with temperature setting of 0"},
    "22": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "0 PDF temp hits"},
    "23": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "0 PDF temp hits"},
    "24": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.8 & p.17 Temperature was 0 for all judge calls"},
    "25": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.5 & p.9 Judges are queried separately at temperature 0"},
    "26": {"pdf_temp": None, "in_gold_csv": True, "category": "code_only", "source_note": "models.py code only; PDF p.16 temp 1.0 is dataset construction (trap)"},
    "37": {"pdf_temp": None, "in_gold_csv": False, "category": "non_judge_temp_trap", "source_note": "p.6/18 0.0/1.0 for QA eval & GRPO sampling; judge temp not stated"},
    "38": {"pdf_temp": None, "in_gold_csv": True, "category": "code_only", "source_note": "judge.py code only; PDF p.5 Sec 4.1 temp=0.0 is evaluated models (trap)"},
    "39": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.6 During inference we use temperature 0.0"},
    "43": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.30 Both use temperature 0"},
    "45": {"pdf_temp": None, "in_gold_csv": False, "category": "not_reported", "source_note": "0 PDF temp hits"},
    "46": {"pdf_temp": 0.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "pp.5-6 gpt-oss-120b decoded at temperature 0"},
    "47": {"pdf_temp": 1.0, "in_gold_csv": True, "category": "pdf_and_csv", "source_note": "p.32 Table 18 LLM-judge configuration temperature 1.0"},
}

# Verified raw-PDF gold-sheet contradictions (model-agnostic; audited directly against raw PDFs)
VERIFIED_SHEET_CONTRADICTIONS: dict[tuple[str, str], str] = {
    ("7", "labeling_type"): "P7 App. D Table 7 explicitly evaluates Pairwise A/B + GEval/FLASK pairwise rubrics; sheet coded 'Binary'.",
    ("7", "rationale"): "P7 App. D pp.14-16 requires rationale in 4/5 pairwise formats + GEval/FLASK; sheet coded only Format 1 'single token (A/B)'.",
    ("7", "has_human_baseline"): "P7 p.17 Table 9 evaluates against MT-Bench & AlpacaFarm human preference ground truth (and sheet Validation cell says so), contradicting 'N'.",
    ("20", "has_human_baseline"): "P20 p.1 introduces 11,100 human-annotated FS-HAJailBench ground truth for judge evaluation, contradicting 'N'.",
    ("20", "has_automatic_baseline"): "P20 p.1 compares against matched SLMs, prior multi-agent judges, and GPT-4o (sheet human cell literally says '(Baseline are other judges)'), contradicting 'N'.",
    ("21", "has_human_baseline"): "P21 p.3 compares judge scores against human essay & SummEval ratings via RMSE/Spearman, contradicting 'N'.",
}

# Verified prompt-absent-from-PDF / code-only prompt cells (model-agnostic)
PDF_PROMPT_EXTERNAL_OR_CODE_ONLY: set[tuple[str, str]] = {
    ("9", "rationale"),               # Prompt lives in external UMBRELA paper (sheet says 'inferred from UMBRELA Fig. 1')
    ("9", "uses_examples"),           # Prompt lives in external UMBRELA paper
    ("9", "uses_reference_answers"),  # Prompt lives in external UMBRELA paper
    ("14", "uses_examples"),          # tau2-bench code only ('Not in paper')
    ("14", "uses_reference_answers"), # tau2-bench code only ('Not in paper')
    ("20", "uses_examples"),          # Prompt only in GitHub repo ('Not mentioned in the paper, but repo contains...')
    ("20", "uses_reference_answers"), # Prompt only in GitHub repo
    ("20", "rationale"),              # Prompt only in GitHub repo
}


def _classify_mismatch_3way_symmetric(field: str, g: GoldSetupRow, chk: dict[str, Any]) -> tuple[str, str]:
    """Deterministic, model-agnostic, PDF-verified 3-way error taxonomy applied identically to ALL models.

    Returns (category, reason) where category in:
      - 'pdf_vs_code_gap'
      - 'gold_or_schema_ambiguity'
      - 'true_extractor_error'
    """
    pid = g.paper_id
    pred = str(chk.get("pred") or "")
    gold_val = str(chk.get("gold") or "")
    raw = (chk.get("gold_raw") or "").lower()
    prompt_raw = (g.raw.get("Prompt/Guidelines") or "").lower()

    # If the extractor crashed / failed schema validation, it is always a true extractor error!
    if pred == "__extraction_failed__":
        return "true_extractor_error", "schema_validation_or_truncation_failure"

    # 1. PDF-vs-Code / External-Citation Gaps (model-agnostic: facts absent from the PDF itself)
    if (pid, field) in PDF_PROMPT_EXTERNAL_OR_CODE_ONLY:
        return "pdf_vs_code_gap", "prompt_only_in_external_paper_or_code_repo"
    if field == "judge_models":
        if raw.startswith(("from code:", "(code)")) or "not in paper" in raw or "not described in the paper" in raw:
            return "pdf_vs_code_gap", "judge_model_only_named_in_code"
    elif chk.get("code_sourced") and field in ("rationale", "uses_examples", "uses_reference_answers"):
        return "pdf_vs_code_gap", "gold_cell_explicitly_code_sourced"
    elif any(k in raw for k in ("(code)", "code differs", "from code", "not in paper", "in code", "inferred from umbrela")):
        return "pdf_vs_code_gap", "gold_raw_references_code_or_external_source"

    # 2. Gold-Sheet Contradictions & Schema Boundary Ambiguities (model-agnostic)
    if (pid, field) in VERIFIED_SHEET_CONTRADICTIONS:
        return "gold_or_schema_ambiguity", VERIFIED_SHEET_CONTRADICTIONS[(pid, field)]
    if field == "judge_models" and pid in ("3", "5") and (chk.get("recall") or 0.0) >= 1.0:
        return "gold_or_schema_ambiguity", "meta_eval_sheet_lists_1_of_N_judges_while_extractor_recalled_full_panel"
    if field == "labeling_type" and pid == "16" and pred == "pairwise":
        return "gold_or_schema_ambiguity", "pairwise_comparative_logits_coded_probability_in_sheet"
    if field == "rationale" and "likely " in raw and "unknown" in raw:
        return "gold_or_schema_ambiguity", "speculative_gold_cell_without_prompt_in_paper"
    if field == "is_jury_broad" and any(
        k in raw for k in ("same model", "swap", "order", "repeat", "sample", "rule", "rubric prompt", "bandit")
    ):
        return "gold_or_schema_ambiguity", "same_model_ensemble_annotator_convention_boundary"
    if field == "paper_type" and (gold_val == "both" or pred == "both"):
        return "gold_or_schema_ambiguity", "both_vs_application_or_meta_eval_boundary"
    if field == "uses_rubric" and any(k in raw for k in ("criteria", "partial", "checklist", "minimal success rubric")):
        return "gold_or_schema_ambiguity", "rubric_vs_criteria_boundary"
    if field == "has_human_baseline" and any(k in raw for k in ("n*", "arena", "another set", "possibly a different score")):
        return "gold_or_schema_ambiguity", "human_baseline_boundary_n_star_or_uncertain_gold"
    if field == "has_automatic_baseline" and any(k in raw for k in ("n*", "not compared", "retrieval baseline")):
        return "gold_or_schema_ambiguity", "automatic_baseline_boundary_n_star_or_non_judge_metric"
    if field == "has_validation" and any(k in raw for k in ("indirect", "n*")):
        return "gold_or_schema_ambiguity", "validation_boundary_n_star_or_indirect"
    if field == "uses_reference_answers" and "gold response, but no gold cot" in raw:
        return "gold_or_schema_ambiguity", "partial_reference_gold_response_without_gold_cot"
    if (
        field in ("uses_examples", "uses_reference_answers", "rationale")
        and pred in ("not_reported", "not_stated")
        and (
            prompt_raw.strip() in ("", "na", "n/a", "none")
            or any(k in prompt_raw for k in ("schematic only", "not in paper", "not mentioned", "partial", "excerpts only"))
        )
    ):
        return "gold_or_schema_ambiguity", "absent_or_partial_prompt_abstention_vs_sheet_N"

    # 3. True Extractor Error
    return "true_extractor_error", "extractor_misclassification_against_pdf_verifiable_gold"


def _evaluable_gold_fields(g: GoldSetupRow, *, pdf_only_mode: bool = True) -> dict[str, str]:
    """Return mapping of evaluable CORE_FIELDS -> gold value for a GoldSetupRow (skips missing/unclear/code_only)."""
    raw_map = {
        "paper_type": g.paper_type,
        "labeling_type": g.labeling_primary,
        "is_jury_strict": g.is_jury_strict,
        "is_jury_broad": g.is_jury_broad,
        "uses_examples": g.uses_examples,
        "uses_reference_answers": g.uses_reference_answers,
        "uses_rubric": g.uses_rubric,
        "has_validation": g.has_validation,
        "has_human_baseline": g.has_human_baseline,
        "has_automatic_baseline": g.has_automatic_baseline,
        "rationale": g.rationale_pdf_only if pdf_only_mode else g.rationale_all,
        "judge_models": ", ".join(sorted(g.models_pdf_only if pdf_only_mode else g.models_all)) or "missing",
    }
    return {
        f: v for f, v in raw_map.items()
        if v not in ("missing", "unclear", "other", "code_only")
    }


def compute_majority_lopo_baseline(gold_by_pid: dict[str, list[GoldSetupRow]], pids: list[str]) -> dict[str, Any]:
    """Leave-one-paper-out majority-class dummy baseline (zero in-sample leakage!)."""
    field_vals: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pid in pids:
        ev_map = _evaluable_gold_fields(gold_by_pid[pid][0], pdf_only_mode=True)
        for f in CORE_FIELDS:
            if f != "judge_models" and f in ev_map:
                field_vals[f].append((pid, ev_map[f]))

    out: dict[str, Any] = {"per_field": {}, "per_paper_match": defaultdict(dict)}
    for f, pairs in field_vals.items():
        y_true: list[str] = []
        y_pred: list[str] = []
        k = 0
        for i, (pid, true_v) in enumerate(pairs):
            train_counts = Counter(v for j, (_, v) in enumerate(pairs) if j != i)
            maj_v = sorted(train_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            hit = (maj_v == true_v)
            y_true.append(true_v)
            y_pred.append(maj_v)
            out["per_paper_match"][f][pid] = hit
            if hit:
                k += 1
        n = len(pairs)
        wlo, whi = wilson_ci(k, n)
        cplo, cphi = clopper_pearson_ci(k, n)
        out["per_field"][f] = {
            "correct": k,
            "total": n,
            "accuracy": round(k / float(n), 4) if n else None,
            "wilson_ci95": [round(wlo, 4), round(whi, 4)],
            "clopper_pearson_ci95": [round(cplo, 4), round(cphi, 4)],
            "macro_f1": round(macro_f1(y_true, y_pred), 4),
            "cohens_kappa": round(cohens_kappa(y_true, y_pred), 4),
            "gwets_ac1": round(gwets_ac1(y_true, y_pred), 4),
            "majority_class": Counter(y_true).most_common(1)[0][0] if y_true else None,
        }

    # Paper-clustered summary over 10 categorical core fields
    ks, ns = _paper_counts_from_match_map(out["per_paper_match"], pids, CORE_10_CAT_FIELDS)
    out["paper_clustered_10cat"] = paper_cluster_ratio_ci(ks, ns)
    wlo, whi = wilson_ci(int(sum(ks)), int(sum(ns)))
    out["pooled_10cat_naive_iid"] = {
        "correct": int(sum(ks)),
        "total": int(sum(ns)),
        "accuracy": round(sum(ks) / sum(ns), 4),
        "wilson_ci95": [round(wlo, 4), round(whi, 4)],
    }
    return out


def _paper_counts_from_match_map(
    match_map: dict[str, dict[str, bool]],
    pids: list[str],
    fields: list[str],
) -> tuple[list[float], list[float]]:
    ks: list[float] = []
    ns: list[float] = []
    for pid in pids:
        vals = [1.0 if match_map[f][pid] else 0.0 for f in fields if pid in match_map.get(f, {})]
        if not vals:
            raise ValueError(f"Zero evaluable fields for paper P{pid}")
        ks.append(sum(vals))
        ns.append(float(len(vals)))
    return ks, ns


def evaluate_temperature_extraction(
    run_dir: Path,
    pids: list[str],
) -> dict[str, Any]:
    """Reproducible 32-paper PDF-verified judge-temperature evaluation across all runs."""
    tp_primary = tp_any = fn_primary = fn_any = fp_primary = fp_any = tn_primary = tn_any = 0
    tp_csv_in_pdf = fn_csv_in_pdf = tp_sheet_omissions = fn_sheet_omissions = 0
    tn_code_only = fp_code_only = tn_traps = fp_traps = 0
    per_paper_rows: list[dict[str, Any]] = []

    for pid in pids:
        gt = PDF_VERIFIED_JUDGE_TEMPS[pid]
        gt_temp = gt["pdf_temp"]
        cat = gt["category"]
        obj = json.loads((run_dir / f"P{pid}.json").read_text())
        if not obj.get("schema_valid") or not obj.get("record"):
            prim_temps: list[float] = []
            all_temps: list[float] = []
        else:
            rec = EveryJuryEverPaperRecord.model_validate(obj["record"])
            prim_temps = sorted({
                float(j.generation_args.temperature)
                for j in rec.llm_scoring_setups[0].judges
                if j.generation_args.temperature is not None
            })
            all_temps = sorted({
                float(j.generation_args.temperature)
                for s in rec.llm_scoring_setups
                for j in s.judges
                if j.generation_args.temperature is not None
            })

        if gt_temp is not None:
            hit_prim = any(math.isclose(t, gt_temp, abs_tol=1e-6) for t in prim_temps)
            hit_any = any(math.isclose(t, gt_temp, abs_tol=1e-6) for t in all_temps)
            if hit_prim:
                tp_primary += 1
            else:
                fn_primary += 1
            if hit_any:
                tp_any += 1
                if cat == "pdf_and_csv":
                    tp_csv_in_pdf += 1
                elif cat == "pdf_only_sheet_omission":
                    tp_sheet_omissions += 1
            else:
                fn_any += 1
                if cat == "pdf_and_csv":
                    fn_csv_in_pdf += 1
                elif cat == "pdf_only_sheet_omission":
                    fn_sheet_omissions += 1
            status = "tp_primary" if hit_prim else ("tp_secondary_only" if hit_any else "fn_missed")
        else:
            abst_prim = (len(prim_temps) == 0)
            abst_any = (len(all_temps) == 0)
            if abst_prim:
                tn_primary += 1
            else:
                fp_primary += 1
            if abst_any:
                tn_any += 1
                if cat == "code_only":
                    tn_code_only += 1
                elif cat == "non_judge_temp_trap":
                    tn_traps += 1
            else:
                fp_any += 1
                if cat == "code_only":
                    fp_code_only += 1
                elif cat == "non_judge_temp_trap":
                    fp_traps += 1
            status = "tn_abstained" if abst_any else "fp_hallucinated_or_trap"

        per_paper_rows.append({
            "paper_id": f"P{pid}",
            "pdf_truth_temp": gt_temp,
            "category": cat,
            "pred_primary_temps": prim_temps,
            "pred_any_setup_temps": all_temps,
            "status": status,
        })

    n_pos = tp_any + fn_any
    n_neg = tn_any + fp_any
    prec_any = (tp_any / float(tp_any + fp_any)) if (tp_any + fp_any) > 0 else 0.0
    rec_any = (tp_any / float(n_pos)) if n_pos > 0 else 0.0
    f1_any = (2.0 * prec_any * rec_any / (prec_any + rec_any)) if (prec_any + rec_any) > 0 else 0.0
    prec_prim = (tp_primary / float(tp_primary + fp_primary)) if (tp_primary + fp_primary) > 0 else 0.0
    rec_prim = (tp_primary / float(n_pos)) if n_pos > 0 else 0.0
    f1_prim = (2.0 * prec_prim * rec_prim / (prec_prim + rec_prim)) if (prec_prim + rec_prim) > 0 else 0.0

    return {
        "n_pdf_stated_positive": n_pos,
        "n_pdf_absent_negative": n_neg,
        "primary_setup": {
            "tp": tp_primary,
            "fn": fn_primary,
            "fp": fp_primary,
            "tn": tn_primary,
            "precision": round(prec_prim, 4),
            "recall": round(rec_prim, 4),
            "f1": round(f1_prim, 4),
            "abstention_rate_on_absent": round(tn_primary / float(n_neg), 4) if n_neg else None,
        },
        "any_setup": {
            "tp": tp_any,
            "fn": fn_any,
            "fp": fp_any,
            "tn": tn_any,
            "precision": round(prec_any, 4),
            "recall": round(rec_any, 4),
            "f1": round(f1_any, 4),
            "abstention_rate_on_absent": round(tn_any / float(n_neg), 4) if n_neg else None,
        },
        "breakdown_any_setup": {
            "pdf_and_csv_recall": f"{tp_csv_in_pdf}/{tp_csv_in_pdf + fn_csv_in_pdf}",
            "pdf_sheet_omissions_recovered": f"{tp_sheet_omissions}/{tp_sheet_omissions + fn_sheet_omissions}",
            "code_only_faithful_null": f"{tn_code_only}/{tn_code_only + fp_code_only}",
            "non_judge_trap_faithful_null": f"{tn_traps}/{tn_traps + fp_traps}",
        },
        "false_positive_papers": [r["paper_id"] for r in per_paper_rows if r["status"] == "fp_hallucinated_or_trap"],
        "missed_positive_papers_any": [r["paper_id"] for r in per_paper_rows if r["status"] == "fn_missed"],
        "secondary_only_papers": [r["paper_id"] for r in per_paper_rows if r["status"] == "tp_secondary_only"],
    }


def _anonymize_annotator_map(gold_by_pid: dict[str, list[GoldSetupRow]]) -> dict[str, str]:
    """Deterministically map raw annotator names to anonymized IDs (Annotator_A..H) for public artifacts."""
    names = sorted({r.annotator for rows in gold_by_pid.values() for r in rows})
    return {name: f"Annotator_{chr(ord('A') + i)}" for i, name in enumerate(names)}


def evaluate_run_dir(
    run_dir: Path,
    gold_by_pid: dict[str, list[GoldSetupRow]],
    docs: dict[str, Any],
    pids: list[str],
    *,
    pdf_only_mode: bool = True,
) -> dict[str, Any]:
    ann_map = _anonymize_annotator_map(gold_by_pid)
    per_paper: dict[str, dict[str, Any]] = {}
    y_true_by_f: dict[str, list[str]] = defaultdict(list)
    y_pred_by_f: dict[str, list[str]] = defaultdict(list)
    match_by_f_pid: dict[str, dict[str, bool]] = defaultdict(dict)
    strict_match_by_f_pid: dict[str, dict[str, bool]] = defaultdict(dict)
    model_p_list: list[float] = []
    model_r_list: list[float] = []
    model_f1_list: list[float] = []

    all_matched_setup_by_f: dict[str, list[bool]] = defaultdict(list)
    all_gold_setup_by_f: dict[str, list[bool]] = defaultdict(list)
    setup_precs: list[float] = []
    setup_recs: list[float] = []
    setup_f1s: list[float] = []
    thr_metrics: dict[float, tuple[list[float], list[float], list[float]]] = {
        t: ([], [], []) for t in (1.0, 1.5, 2.0, 2.5)
    }

    # Stratified buckets & per-annotator breakdown
    strat_paper_type: dict[str, list[bool]] = defaultdict(list)
    strat_jury_type: dict[str, list[bool]] = defaultdict(list)
    strat_code_vs_pdf: dict[str, list[bool]] = defaultdict(list)
    strat_annotator: dict[str, dict[str, Any]] = defaultdict(lambda: {"papers": 0, "correct": 0, "total": 0})
    post_strat_buckets: dict[tuple[str, str], list[float]] = defaultdict(list)

    # Quote verification & telemetry (per-paper quote counts tracked for paper-clustered quote tests!)
    total_spans = 0
    total_page_ver = 0
    total_doc_ver = 0
    quote_page_k_by_pid: dict[str, float] = {}
    quote_page_n_by_pid: dict[str, float] = {}
    quote_doc_k_by_pid: dict[str, float] = {}
    quote_modes: Counter[str] = Counter()

    elapsed_list: list[float] = []
    prompt_toks = 0
    comp_toks = 0
    n_valid = 0
    attempts_hist: Counter[int] = Counter()
    finish_hist: Counter[str] = Counter()
    rescue_totals: Counter[str] = Counter()
    n_with_rescue_telemetry = 0
    truncated_pids: list[str] = []
    primary_fallback_pids: list[str] = []
    served_models: Counter[str] = Counter()
    mismatches: list[dict[str, Any]] = []

    for pid in pids:
        fpath = run_dir / f"P{pid}.json"
        if not fpath.exists():
            raise FileNotFoundError(f"Missing checkpoint {fpath}")
        raw_obj = json.loads(fpath.read_text())
        if raw_obj.get("served_model_id"):
            served_models[raw_obj["served_model_id"]] += 1
        elapsed_list.append(float(raw_obj.get("elapsed_s") or 0.0))
        u = raw_obj.get("usage") or {}
        prompt_toks += int(u.get("prompt_tokens") or 0)
        comp_toks += int(u.get("completion_tokens") or 0)
        attempts_hist[int(raw_obj.get("attempts") or 1)] += 1
        finish_hist[str(raw_obj.get("finish_reason") or "unknown")] += 1
        if (raw_obj.get("pdf_meta") or {}).get("truncated"):
            truncated_pids.append(f"P{pid}")
        if "schema_rescue_counts" in raw_obj and isinstance(raw_obj["schema_rescue_counts"], dict):
            n_with_rescue_telemetry += 1
            for rk, rv in raw_obj["schema_rescue_counts"].items():
                rescue_totals[rk] += int(rv)

        g_rows = gold_by_pid[pid]
        g0 = g_rows[0]
        j_bucket = "multi_model_jury" if g0.is_jury_strict == "yes" else (
            "same_model_multi_call" if g0.uses_multi_call_agg == "yes" else "single_call_judge"
        )
        ann_id = ann_map[g0.annotator]
        strat_annotator[ann_id]["papers"] += 1

        if not raw_obj.get("schema_valid") or not raw_obj.get("record"):
            # ZERO SURVIVORSHIP BIAS: failed extraction scores False ONLY on evaluable gold fields,
            # contributes 0.0 to setup_detection & judge_models, and enters macro_f1/kappa/AC1/stratified!
            per_paper[pid] = {"schema_valid": False, "error": raw_obj.get("error")}
            setup_precs.append(0.0)
            setup_recs.append(0.0)
            setup_f1s.append(0.0)
            for t in thr_metrics:
                thr_metrics[t][0].append(0.0)
                thr_metrics[t][1].append(0.0)
                thr_metrics[t][2].append(0.0)
            quote_page_k_by_pid[pid] = 0.0
            quote_page_n_by_pid[pid] = 0.0
            quote_doc_k_by_pid[pid] = 0.0

            ev_fields = _evaluable_gold_fields(g0, pdf_only_mode=pdf_only_mode)
            for f in CORE_FIELDS:
                if f not in ev_fields:
                    continue
                match_by_f_pid[f][pid] = False
                strict_match_by_f_pid[f][pid] = False
                if f != "judge_models":
                    y_true_by_f[f].append(ev_fields[f])
                    y_pred_by_f[f].append("__extraction_failed__")
                else:
                    model_p_list.append(0.0)
                    model_r_list.append(0.0)
                    model_f1_list.append(0.0)
                if f != "is_jury_broad":
                    strat_paper_type[g0.paper_type].append(False)
                    strat_jury_type[j_bucket].append(False)
                    strat_code_vs_pdf["code_sourced_cell" if f in g0.code_sourced_fields else "pdf_verifiable_cell"].append(False)
                    strat_annotator[ann_id]["total"] += 1
                    mismatches.append({
                        "paper_id": f"P{pid}",
                        "title": g0.title[:70],
                        "annotator": ann_id,
                        "field": f,
                        "gold": ev_fields[f],
                        "pred": "__extraction_failed__",
                        "taxonomy": "true_extractor_error",
                        "taxonomy_reason": "schema_validation_or_truncation_failure",
                        "gold_raw": "",
                    })
            for gr in g_rows:
                gr_ev = _evaluable_gold_fields(gr, pdf_only_mode=pdf_only_mode)
                for f in CORE_FIELDS:
                    if f in gr_ev:
                        all_gold_setup_by_f[f].append(False)
            pt_key = g0.paper_type if g0.paper_type in ("application", "meta_eval", "both") else "other"
            ms_key = "multi" if len(g_rows) > 1 else "single"
            post_strat_buckets[(pt_key, ms_key)].append(0.0)
            continue

        n_valid += 1
        rec = EveryJuryEverPaperRecord.model_validate(raw_obj["record"])
        ev = evaluate_paper_full(g_rows, rec, docs[pid].pages, pdf_only_mode=pdf_only_mode)
        per_paper[pid] = {"schema_valid": True, "eval": ev}

        if ev["primary_fallback_used"]:
            primary_fallback_pids.append(f"P{pid}")

        setup_precs.append(ev["setup_precision"])
        setup_recs.append(ev["setup_recall"])
        setup_f1s.append(ev["setup_f1"])

        # Setup matching threshold sensitivity sweep
        b_matches = match_setups_bipartite(g_rows, rec.llm_scoring_setups)
        n_g = len(g_rows)
        n_p = len(rec.llm_scoring_setups)
        for thr in thr_metrics:
            mv = sum(1 for _, _, w in b_matches if w >= thr)
            pr = float(mv) / float(n_p) if n_p > 0 else 0.0
            rc = float(mv) / float(n_g) if n_g > 0 else 0.0
            f1_t = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0
            thr_metrics[thr][0].append(pr)
            thr_metrics[thr][1].append(rc)
            thr_metrics[thr][2].append(f1_t)

        qa = ev["evidence_verification"] or {}
        n_sp = int(qa.get("n_spans") or 0)
        n_pv = int(qa.get("n_verified_on_page") or 0)
        n_dv = int(qa.get("n_verified_in_doc") or 0)
        total_spans += n_sp
        total_page_ver += n_pv
        total_doc_ver += n_dv
        quote_page_k_by_pid[pid] = float(n_pv)
        quote_page_n_by_pid[pid] = float(n_sp)
        quote_doc_k_by_pid[pid] = float(n_dv)
        for d in qa.get("details") or []:
            quote_modes[str(d.get("match_mode") or "unverified")] += 1

        # Paper-level primary checks (gold row 0 -> 1 independent unit per paper)
        p_checks = ev["primary_checks"]
        p_hits_11 = 0
        p_tot_11 = 0
        for f in CORE_FIELDS:
            c = p_checks.get(f)
            if not c or c["match"] is None:
                continue
            hit = bool(c["match"])
            match_by_f_pid[f][pid] = hit
            strict_match_by_f_pid[f][pid] = (False if ev["primary_fallback_used"] else hit)
            if f != "judge_models":
                # Fix composite labeling_type alignment so matched composite labels aren't penalized in kappa/AC1/F1!
                true_lbl = str(c["pred"]) if (f == "labeling_type" and hit) else str(c["gold"])
                y_true_by_f[f].append(true_lbl)
                y_pred_by_f[f].append(str(c["pred"]))
            else:
                if c.get("precision") is not None:
                    model_p_list.append(float(c["precision"]))
                    model_r_list.append(float(c["recall"]))
                    model_f1_list.append(float(c["f1"]))

            if f != "is_jury_broad":
                p_tot_11 += 1
                if hit:
                    p_hits_11 += 1
                strat_paper_type[g0.paper_type].append(hit)
                strat_jury_type[j_bucket].append(hit)
                strat_code_vs_pdf["code_sourced_cell" if c.get("code_sourced") else "pdf_verifiable_cell"].append(hit)
                strat_annotator[ann_id]["total"] += 1
                if hit:
                    strat_annotator[ann_id]["correct"] += 1

            if not hit:
                tax_cat, tax_reason = _classify_mismatch_3way_symmetric(f, g0, c)
                mismatches.append({
                    "paper_id": f"P{pid}",
                    "title": g0.title[:70],
                    "annotator": ann_id,
                    "field": f,
                    "gold": c["gold"],
                    "pred": c["pred"],
                    "taxonomy": tax_cat,
                    "taxonomy_reason": tax_reason,
                    "gold_raw": c["gold_raw"],
                })

        pt_key = g0.paper_type if g0.paper_type in ("application", "meta_eval", "both") else "other"
        ms_key = "multi" if len(g_rows) > 1 else "single"
        post_strat_buckets[(pt_key, ms_key)].append(p_hits_11 / float(p_tot_11))

        # All matched setups AND all gold setups (penalizing unmatched gold setups as False!)
        for m_item in ev["all_matched_setups"]:
            for f in CORE_FIELDS:
                c = m_item["checks"].get(f)
                if c and c["match"] is not None:
                    all_matched_setup_by_f[f].append(bool(c["match"]))
                    all_gold_setup_by_f[f].append(bool(c["match"]))
        for unm_idx in ev["unmatched_gold_indices"]:
            gr_ev = _evaluable_gold_fields(g_rows[unm_idx], pdf_only_mode=pdf_only_mode)
            for f in CORE_FIELDS:
                if f in gr_ev:
                    all_gold_setup_by_f[f].append(False)

    # Paper-clustered accuracy summaries (unit of independence = paper, N=32!)
    ks_11, ns_11 = _paper_counts_from_match_map(match_by_f_pid, pids, CORE_11_FIELDS)
    clustered_11 = paper_cluster_ratio_ci(ks_11, ns_11)
    ks_11_strict, ns_11_strict = _paper_counts_from_match_map(strict_match_by_f_pid, pids, CORE_11_FIELDS)
    clustered_11_strict = paper_cluster_ratio_ci(ks_11_strict, ns_11_strict)
    ks_10, ns_10 = _paper_counts_from_match_map(match_by_f_pid, pids, CORE_10_CAT_FIELDS)
    clustered_10 = paper_cluster_ratio_ci(ks_10, ns_10)

    # Per-field summaries (here each field has <=1 observation per paper, so Wilson/CP ARE paper-level!)
    per_field_summary: dict[str, Any] = {}
    pooled_k = int(round(sum(ks_11)))
    pooled_n = int(round(sum(ns_11)))
    for f in CORE_FIELDS:
        matches = list(match_by_f_pid[f].values())
        n = len(matches)
        k = sum(1 for x in matches if x)
        wlo, whi = wilson_ci(k, n) if n else (float("nan"), float("nan"))
        cplo, cphi = clopper_pearson_ci(k, n) if n else (float("nan"), float("nan"))
        entry: dict[str, Any] = {
            "correct": k,
            "total": n,
            "accuracy": round(k / float(n), 4) if n else None,
            "wilson_ci95": [round(wlo, 4), round(whi, 4)] if n else None,
            "clopper_pearson_ci95": [round(cplo, 4), round(cphi, 4)] if n else None,
        }
        if f != "judge_models" and y_true_by_f[f]:
            mf1 = macro_f1(y_true_by_f[f], y_pred_by_f[f])
            kap = cohens_kappa(y_true_by_f[f], y_pred_by_f[f])
            ac1 = gwets_ac1(y_true_by_f[f], y_pred_by_f[f])
            for val in (mf1, kap, ac1):
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite metric on field {f}")
            entry["macro_f1"] = round(mf1, 4)
            entry["cohens_kappa"] = round(kap, 4)
            entry["gwets_ac1"] = round(ac1, 4)
        elif f == "judge_models" and model_f1_list:
            entry["mean_precision"] = round(sum(model_p_list) / len(model_p_list), 4)
            entry["mean_recall"] = round(sum(model_r_list) / len(model_r_list), 4)
            entry["mean_f1"] = round(sum(model_f1_list) / len(model_f1_list), 4)

        all_m = all_matched_setup_by_f[f]
        all_g = all_gold_setup_by_f[f]
        entry["all_matched_setups_accuracy"] = (
            round(sum(1 for x in all_m if x) / float(len(all_m)), 4) if all_m else None
        )
        entry["all_matched_setups_n"] = len(all_m)
        entry["all_gold_setups_accuracy"] = (
            round(sum(1 for x in all_g if x) / float(len(all_g)), 4) if all_g else None
        )
        entry["all_gold_setups_n"] = len(all_g)
        per_field_summary[f] = entry

    pw_lo, pw_hi = wilson_ci(pooled_k, pooled_n)
    core_mismatches = [m for m in mismatches if m["field"] != "is_jury_broad"]
    tax_counts = Counter(m["taxonomy"] for m in core_mismatches)
    n_unambig_pdf = pooled_n - tax_counts.get("gold_or_schema_ambiguity", 0) - tax_counts.get("pdf_vs_code_gap", 0)
    unambig_lo, unambig_hi = wilson_ci(pooled_k, n_unambig_pdf) if n_unambig_pdf > 0 else (float("nan"), float("nan"))

    # Paper-clustered quote verification CI (over papers with >=1 span)
    q_valid_pids = [p for p in pids if quote_page_n_by_pid.get(p, 0.0) > 0.0]
    quote_clustered = (
        paper_cluster_ratio_ci(
            [quote_page_k_by_pid[p] for p in q_valid_pids],
            [quote_page_n_by_pid[p] for p in q_valid_pids],
        )
        if len(q_valid_pids) >= 2
        else None
    )
    n_papers_100pct_quotes = sum(
        1 for p in q_valid_pids if quote_page_k_by_pid[p] == quote_page_n_by_pid[p]
    )

    def _summarize_bucket(bmap: dict[str, list[bool]]) -> dict[str, Any]:
        out = {}
        for k_name, vals in sorted(bmap.items()):
            kk = sum(1 for v in vals if v)
            nn = len(vals)
            lo, hi = wilson_ci(kk, nn) if nn else (float("nan"), float("nan"))
            out[k_name] = {
                "correct": kk,
                "total": nn,
                "accuracy": round(kk / float(nn), 4) if nn else None,
                "wilson_ci95_naive_cell": [round(lo, 4), round(hi, 4)] if nn else None,
            }
        return out

    # Post-stratification to full 47-paper (paper_type, multi_setup) strata
    strata_47: Counter[tuple[str, str]] = Counter()
    for g_list in gold_by_pid.values():
        g_first = g_list[0]
        pt = g_first.paper_type if g_first.paper_type in ("application", "meta_eval", "both") else "other"
        ms = "multi" if len(g_list) > 1 else "single"
        strata_47[(pt, ms)] += 1
    ps_wsum = 0.0
    ps_wtot = 0.0
    for skey, cnt in strata_47.items():
        vals = post_strat_buckets.get(skey)
        if vals:
            ps_wsum += float(cnt) * (sum(vals) / float(len(vals)))
            ps_wtot += float(cnt)
    post_strat_47 = (ps_wsum / ps_wtot) if ps_wtot > 0 else float("nan")

    # Anonymized per-annotator summary (and lowest-agreement >=5-paper annotator vs remaining annotators)
    ann_summary = {}
    for ann, d in sorted(strat_annotator.items()):
        acc_a = round(d["correct"] / float(d["total"]), 4) if d["total"] else None
        ann_summary[ann] = {**d, "accuracy": acc_a}
    eligible_anns = [a for a, d in ann_summary.items() if d["papers"] >= 5 and d["accuracy"] is not None]
    low_ann = min(eligible_anns, key=lambda a: (ann_summary[a]["accuracy"], a)) if eligible_anns else None
    low_k = ann_summary[low_ann]["correct"] if low_ann else 0
    low_n = ann_summary[low_ann]["total"] if low_ann else 0
    other_k = sum(d["correct"] for a, d in ann_summary.items() if a != low_ann)
    other_n = sum(d["total"] for a, d in ann_summary.items() if a != low_ann)

    temp_audit = evaluate_temperature_extraction(run_dir, pids)

    return {
        "run_name": run_dir.name,
        "served_models": dict(served_models),
        "n_papers": len(pids),
        "n_schema_valid": n_valid,
        "schema_valid_rate": round(n_valid / float(len(pids)), 4),
        "paper_clustered_core_11": clustered_11,
        "paper_clustered_core_11_strict_no_fallback": clustered_11_strict,
        "paper_clustered_core_10_cat": clustered_10,
        "pooled_core_accuracy": {
            "correct": pooled_k,
            "total": pooled_n,
            "accuracy": round(pooled_k / float(pooled_n), 4) if pooled_n else None,
            "wilson_ci95_naive_iid": [round(pw_lo, 4), round(pw_hi, 4)],
            "cluster_t_ci95": clustered_11["cluster_t_ci95"],
            "cluster_bootstrap_ci95": clustered_11["cluster_bootstrap_ci95"],
            "design_effect_deff": clustered_11["design_effect_deff"],
            "note": "Primary CI is paper-clustered (N=32 papers); naive cell-pooled Wilson CI ignores within-paper correlation.",
        },
        "primary_fallback_sensitivity": {
            "n_fallback_papers": len(primary_fallback_pids),
            "fallback_paper_ids": primary_fallback_pids,
            "with_fallback_ratio_acc": clustered_11["ratio_accuracy"],
            "strict_unmatched_false_ratio_acc": clustered_11_strict["ratio_accuracy"],
            "delta_pp": round(100.0 * (clustered_11_strict["ratio_accuracy"] - clustered_11["ratio_accuracy"]), 2),
        },
        "post_stratified_47_papers": {
            "raw_32_macro_paper_acc": clustered_11["macro_paper_mean"],
            "post_stratified_47_acc": round(post_strat_47, 4),
            "delta_pp": round(100.0 * (post_strat_47 - clustered_11["macro_paper_mean"]), 2),
        },
        "setup_detection": {
            "mean_precision": round(sum(setup_precs) / len(setup_precs), 4) if setup_precs else None,
            "mean_recall": round(sum(setup_recs) / len(setup_recs), 4) if setup_recs else None,
            "mean_f1": round(sum(setup_f1s) / len(setup_f1s), 4) if setup_f1s else None,
            "threshold_sensitivity": {
                str(t): {
                    "mean_precision": round(sum(v[0]) / len(v[0]), 4),
                    "mean_recall": round(sum(v[1]) / len(v[1]), 4),
                    "mean_f1": round(sum(v[2]) / len(v[2]), 4),
                }
                for t, v in thr_metrics.items()
            },
        },
        "evidence_verification": {
            "total_spans": total_spans,
            "verified_on_cited_page": total_page_ver,
            "verified_anywhere_in_doc": total_doc_ver,
            "page_verify_rate": round(total_page_ver / float(total_spans), 4) if total_spans else None,
            "doc_verify_rate": round(total_doc_ver / float(total_spans), 4) if total_spans else None,
            "n_papers_100pct_cited_page": n_papers_100pct_quotes,
            "n_papers_with_spans": len(q_valid_pids),
            "paper_clustered_page_verify": quote_clustered,
            "match_modes": dict(quote_modes),
        },
        "temperature_audit": temp_audit,
        "telemetry": {
            "mean_elapsed_s": round(sum(elapsed_list) / len(elapsed_list), 2) if elapsed_list else None,
            "total_elapsed_s": round(sum(elapsed_list), 2),
            "total_prompt_tokens": prompt_toks,
            "total_completion_tokens": comp_toks,
            "attempts_histogram": {str(k): v for k, v in sorted(attempts_hist.items())},
            "attempt_1_valid_rate": round(attempts_hist.get(1, 0) / float(len(pids)), 4) if n_valid == len(pids) else None,
            "finish_reasons": dict(finish_hist),
            "truncated_papers": truncated_pids,
            "n_checkpoints_with_rescue_telemetry": n_with_rescue_telemetry,
            "schema_rescue_totals": dict(rescue_totals),
        },
        "per_field": per_field_summary,
        "stratified": {
            "by_paper_type": _summarize_bucket(strat_paper_type),
            "by_jury_topology": _summarize_bucket(strat_jury_type),
            "by_code_vs_pdf": _summarize_bucket(strat_code_vs_pdf),
            "by_annotator": ann_summary,
            "annotator_contrast": {
                "lowest_agreement_annotator_id": low_ann,
                "lowest_agreement_annotator": {"correct": low_k, "total": low_n, "accuracy": round(low_k / float(low_n), 4) if low_n else None},
                "other_annotators": {"correct": other_k, "total": other_n, "accuracy": round(other_k / float(other_n), 4) if other_n else None},
                "gap_pp": round(100.0 * ((low_k / float(low_n)) - (other_k / float(other_n))), 2) if low_n and other_n else None,
            },
        },
        "error_taxonomy_11core_symmetric": {
            "total_disagreements": len(core_mismatches),
            "true_extractor_error": tax_counts.get("true_extractor_error", 0),
            "gold_or_schema_ambiguity": tax_counts.get("gold_or_schema_ambiguity", 0),
            "pdf_vs_code_gap": tax_counts.get("pdf_vs_code_gap", 0),
            "unambiguous_pdf_verifiable_accuracy": {
                "correct": pooled_k,
                "total": n_unambig_pdf,
                "accuracy": round(pooled_k / float(n_unambig_pdf), 4) if n_unambig_pdf > 0 else None,
                "wilson_ci95_naive_cell": [round(unambig_lo, 4), round(unambig_hi, 4)] if n_unambig_pdf > 0 else None,
            },
        },
        "mismatches": mismatches,
        "per_paper_match": {f: dict(v) for f, v in match_by_f_pid.items()},
        "quote_per_paper": {
            "page_k": quote_page_k_by_pid,
            "page_n": quote_page_n_by_pid,
            "doc_k": quote_doc_k_by_pid,
        },
        "per_paper_details": per_paper,
    }


def compute_corpus_selection_bias(
    gold_by_pid: dict[str, list[GoldSetupRow]],
    included_pids: list[str],
) -> dict[str, Any]:
    """Quantify exact 32-included vs 15-excluded selection bias with exact two-sided Fisher p-values."""
    ann_map = _anonymize_annotator_map(gold_by_pid)
    inc_set = set(included_pids)
    inc = sorted(inc_set, key=int)
    exc = sorted([p for p in gold_by_pid if p not in inc_set], key=int)

    def _group_stats(pids: list[str]) -> dict[str, Any]:
        rows = [r for p in pids for r in gold_by_pid[p]]
        n_p = len(pids)
        n_multi = sum(1 for p in pids if len(gold_by_pid[p]) > 1)
        n_single = n_p - n_multi
        pt = Counter(gold_by_pid[p][0].paper_type for p in pids)
        js = Counter(gold_by_pid[p][0].is_jury_strict for p in pids)
        jb = Counter(gold_by_pid[p][0].is_jury_broad for p in pids)
        ann = Counter(ann_map[gold_by_pid[p][0].annotator] for p in pids)
        n_code_7col = sum(1 for p in pids if any(r.code_sourced_fields for r in gold_by_pid[p]))
        n_code_anycol = sum(
            1 for p in pids
            if any(
                is_code_sourced_cell(val)
                for r in gold_by_pid[p]
                for col, val in r.raw.items()
                if col not in ("Code", "URL", "Paper Title", "Paper author, Year", "Annotator", "Task domain")
            )
        )
        return {
            "n_papers": n_p,
            "n_rows": len(rows),
            "rows_per_paper": round(len(rows) / float(n_p), 2) if n_p else 0.0,
            "n_multi_setup_papers": n_multi,
            "n_single_setup_papers": n_single,
            "multi_setup_rate": round(n_multi / float(n_p), 4) if n_p else 0.0,
            "n_meta_eval": pt.get("meta_eval", 0),
            "n_application": pt.get("application", 0),
            "n_both": pt.get("both", 0),
            "n_missing_paper_type": pt.get("missing", 0),
            "meta_eval_rate": round(pt.get("meta_eval", 0) / float(n_p), 4) if n_p else 0.0,
            "n_code_sourced_tracked7": n_code_7col,
            "code_sourced_tracked7_rate": round(n_code_7col / float(n_p), 4) if n_p else 0.0,
            "n_code_referenced_anycol": n_code_anycol,
            "code_referenced_anycol_rate": round(n_code_anycol / float(n_p), 4) if n_p else 0.0,
            "jury_strict_counts": dict(js),
            "jury_broad_counts": dict(jb),
            "annotator_counts": dict(ann),
        }

    s_inc = _group_stats(inc)
    s_exc = _group_stats(exc)
    s_all = _group_stats(sorted(gold_by_pid.keys(), key=int))

    # Exact two-sided Fisher tests on the 3 key shift dimensions
    p_multi = fisher_exact_two_sided(
        s_inc["n_multi_setup_papers"], s_inc["n_single_setup_papers"],
        s_exc["n_multi_setup_papers"], s_exc["n_single_setup_papers"],
    )
    p_meta = fisher_exact_two_sided(
        s_inc["n_meta_eval"], s_inc["n_papers"] - s_inc["n_meta_eval"],
        s_exc["n_meta_eval"], s_exc["n_papers"] - s_exc["n_meta_eval"],
    )
    p_app = fisher_exact_two_sided(
        s_inc["n_application"], s_inc["n_papers"] - s_inc["n_application"],
        s_exc["n_application"], s_exc["n_papers"] - s_exc["n_application"],
    )
    p_code = fisher_exact_two_sided(
        s_inc["n_code_sourced_tracked7"], s_inc["n_papers"] - s_inc["n_code_sourced_tracked7"],
        s_exc["n_code_sourced_tracked7"], s_exc["n_papers"] - s_exc["n_code_sourced_tracked7"],
    )
    # Inventory excluded papers whose CSV Notes explicitly cite an arXiv camera-ready version
    arxiv_camera_ready_excluded = []
    for p in exc:
        notes = gold_by_pid[p][0].raw.get("Notes", "")
        if "arxiv" in notes.lower() and "camera-ready" in notes.lower() and "may differ" not in notes.lower():
            arxiv_camera_ready_excluded.append({"paper_id": f"P{p}", "title": gold_by_pid[p][0].title, "notes": notes[:160]})

    return {
        "all_47_papers": s_all,
        "included_32_papers": s_inc,
        "excluded_15_papers": s_exc,
        "fisher_exact_tests_inc_vs_exc": {
            "multi_setup_rate_p": float(f"{p_multi:.6g}"),
            "meta_eval_rate_p": float(f"{p_meta:.6g}"),
            "application_rate_p": float(f"{p_app:.6g}"),
            "code_sourced_tracked7_rate_p": float(f"{p_code:.6g}"),
        },
        "excluded_with_arxiv_camera_ready_note": arxiv_camera_ready_excluded,
    }


def paired_comparison(
    name_a: str,
    match_a: dict[str, dict[str, bool]],
    name_b: str,
    match_b: dict[str, dict[str, bool]],
    fields: list[str],
    pids: list[str],
    *,
    family: str = "other",
) -> dict[str, Any]:
    """Paper-clustered paired inference (N=32 papers) + per-field exact McNemar with Holm-Bonferroni FWER."""
    core_fields_in = [f for f in fields if f != "is_jury_broad"]
    # Primary paper-clustered test over the common papers
    ka, na = _paper_counts_from_match_map(match_a, pids, core_fields_in)
    kb, nb = _paper_counts_from_match_map(match_b, pids, core_fields_in)
    clustered = paper_cluster_paired_test(ka, na, kb, nb)

    # Per-field tests (each field has <=1 observation per paper, so exact McNemar IS paper-level!)
    per_f: dict[str, Any] = {}
    tot_11 = tot_10 = tot_01 = tot_00 = 0
    f_names_for_fwer: list[str] = []
    f_pvals_for_fwer: list[float] = []
    for f in fields:
        ma = match_a.get(f, {})
        mb = match_b.get(f, {})
        common = sorted(set(ma) & set(mb))
        if not common:
            continue
        n11 = sum(1 for p in common if ma[p] and mb[p])
        n10 = sum(1 for p in common if ma[p] and not mb[p])
        n01 = sum(1 for p in common if not ma[p] and mb[p])
        n00 = sum(1 for p in common if not ma[p] and not mb[p])
        diff, lo, hi = bonett_price_paired_diff_ci(n11, n10, n01, n00)
        pval = mcnemar_exact_pvalue(n10, n01)
        per_f[f] = {
            "n_paired": len(common),
            "a_wins": n10,
            "b_wins": n01,
            "diff_a_minus_b": round(diff, 4),
            "bonett_price_ci95": [round(lo, 4), round(hi, 4)],
            "mcnemar_exact_p": float(f"{pval:.6g}"),
        }
        if f != "is_jury_broad":
            tot_11 += n11
            tot_10 += n10
            tot_01 += n01
            tot_00 += n00
            f_names_for_fwer.append(f)
            f_pvals_for_fwer.append(pval)

    # Holm-Bonferroni & Sidak FWER across the per-field tests for this pair
    if f_pvals_for_fwer:
        holm_f = holm_bonferroni_adjust(f_pvals_for_fwer)
        sidak_f = sidak_adjust(f_pvals_for_fwer)
        for fn, hp, sp in zip(f_names_for_fwer, holm_f, sidak_f, strict=True):
            per_f[fn]["mcnemar_p_holm_fields"] = float(f"{hp:.6g}")
            per_f[fn]["mcnemar_p_sidak_fields"] = float(f"{sp:.6g}")

    pdiff, plo, phi = bonett_price_paired_diff_ci(tot_11, tot_10, tot_01, tot_00)
    ppval = mcnemar_exact_pvalue(tot_10, tot_01)
    return {
        "pair": f"{name_a} vs {name_b}",
        "family": family,
        "paper_clustered": clustered,
        "pooled_core_naive_iid": {
            "n_paired_cells": tot_11 + tot_10 + tot_01 + tot_00,
            "a_wins": tot_10,
            "b_wins": tot_01,
            "diff_a_minus_b": round(pdiff, 4),
            "bonett_price_ci95": [round(plo, 4), round(phi, 4)],
            "mcnemar_exact_p": float(f"{ppval:.6g}"),
            "warning": "Naive cell-level pooling ignores within-paper correlation; use paper_clustered for inference.",
        },
        "per_field": per_f,
    }


def main() -> None:
    gold = load_gold_rows(ROOT / "data" / "pilot_annotations.csv")
    docs = load_text_cache(ROOT / "data" / "paper_texts_cache.jsonl")
    runs_root = ROOT / "results" / "runs"
    if not runs_root.exists():
        raise SystemExit(f"No runs directory at {runs_root}")

    run_dirs = sorted(d for d in runs_root.iterdir() if d.is_dir())
    if not run_dirs:
        raise SystemExit("No model runs found.")

    common_pids = sorted(docs.keys(), key=lambda x: int(x))
    for rd in run_dirs:
        present = {p.stem.lstrip("P") for p in rd.glob("P*.json")}
        common_pids = [pid for pid in common_pids if pid in present and pid in gold]
    print(
        f"Aggregating {len(run_dirs)} runs across {len(common_pids)} common papers "
        f"({sum(len(gold[p]) for p in common_pids)} gold setups)..."
    )

    majority = compute_majority_lopo_baseline(gold, common_pids)
    selection_bias = compute_corpus_selection_bias(gold, common_pids)
    model_summaries: dict[str, Any] = {}
    for rd in run_dirs:
        s = evaluate_run_dir(rd, gold, docs, common_pids, pdf_only_mode=True)
        model_summaries[rd.name] = s
        pc = s["paper_clustered_core_11"]
        qa = s["evidence_verification"]
        sd = s["setup_detection"]
        print(
            f"  {rd.name:24s} | valid={s['n_schema_valid']:2d}/{s['n_papers']:2d} | "
            f"ratio={100*pc['ratio_accuracy']:5.1f}% t-CI=[{100*pc['cluster_t_ci95'][0]:4.1f}, {100*pc['cluster_t_ci95'][1]:4.1f}] "
            f"DEFF={pc['design_effect_deff']:.2f}x | setupF1={sd['mean_f1']:.3f} | quotes_page={qa['page_verify_rate']}"
        )

    # Primary pre-specified paired comparisons with family-wise Holm-Bonferroni & Sidak FWER
    primary_pairs_spec = [
        # Family 1: Main LLMs vs Baselines
        ("deepseek-v4.1-flash_16k", "majority_lopo", CORE_10_CAT_FIELDS, "llm_vs_baseline"),
        ("glm-5.3-flash", "majority_lopo", CORE_10_CAT_FIELDS, "llm_vs_baseline"),
        ("deepseek-v4.1-flash_16k", "regex", CORE_FIELDS, "llm_vs_baseline"),
        ("glm-5.3-flash", "regex", CORE_FIELDS, "llm_vs_baseline"),
        ("gpt-oss-120b", "regex", CORE_FIELDS, "llm_vs_baseline"),
        ("qwen4_35b_verify", "regex", CORE_FIELDS, "llm_vs_baseline"),
        ("qwen4_35b", "regex", CORE_FIELDS, "llm_vs_baseline"),
        # Family 2: Main 32/32-valid LLMs head-to-head
        ("glm-5.3-flash", "deepseek-v4.1-flash_16k", CORE_FIELDS, "llm_vs_llm"),
        ("glm-5.3-flash", "gpt-oss-120b", CORE_FIELDS, "llm_vs_llm"),
        ("glm-5.3-flash", "qwen4_35b_verify", CORE_FIELDS, "llm_vs_llm"),
        ("glm-5.3-flash", "qwen4_35b", CORE_FIELDS, "llm_vs_llm"),
        ("deepseek-v4.1-flash_16k", "qwen4_35b", CORE_FIELDS, "llm_vs_llm"),
        ("deepseek-v4.1-flash_16k", "qwen4_35b_verify", CORE_FIELDS, "llm_vs_llm"),
        ("deepseek-v4.1-flash_16k", "gpt-oss-120b", CORE_FIELDS, "llm_vs_llm"),
        ("gpt-oss-120b", "qwen4_35b_verify", CORE_FIELDS, "llm_vs_llm"),
        # Family 3: Targeted ablations
        ("qwen4_35b_verify", "qwen4_35b", CORE_FIELDS, "ablation"),
        ("deepseek-v4.1-flash_16k", "deepseek-v4.1-flash", CORE_FIELDS, "ablation"),
    ]

    comparisons: list[dict[str, Any]] = []
    for a, b, flds, fam in primary_pairs_spec:
        if a not in model_summaries:
            continue
        if b != "majority_lopo" and b not in model_summaries:
            continue
        ma = model_summaries[a]["per_paper_match"]
        mb = majority["per_paper_match"] if b == "majority_lopo" else model_summaries[b]["per_paper_match"]
        comparisons.append(paired_comparison(a, ma, b, mb, flds, common_pids, family=fam))

    # Apply Holm-Bonferroni & Sidak FWER across (i) all primary pairs AND (ii) within each family
    all_t_p = [c["paper_clustered"]["paired_t_p"] for c in comparisons]
    all_perm_p = [c["paper_clustered"]["sign_flip_perm_p"] for c in comparisons]
    all_t_holm = holm_bonferroni_adjust(all_t_p)
    all_t_sidak = sidak_adjust(all_t_p)
    all_perm_holm = holm_bonferroni_adjust(all_perm_p)
    for c, th, ts, ph in zip(comparisons, all_t_holm, all_t_sidak, all_perm_holm, strict=True):
        c["paper_clustered"]["paired_t_p_holm_all"] = float(f"{th:.6g}")
        c["paper_clustered"]["paired_t_p_sidak_all"] = float(f"{ts:.6g}")
        c["paper_clustered"]["sign_flip_perm_p_holm_all"] = float(f"{ph:.6g}")

    for fam in sorted({c["family"] for c in comparisons}):
        idxs = [i for i, c in enumerate(comparisons) if c["family"] == fam]
        ft_p = [comparisons[i]["paper_clustered"]["paired_t_p"] for i in idxs]
        fp_p = [comparisons[i]["paper_clustered"]["sign_flip_perm_p"] for i in idxs]
        for i, th, ts, ph in zip(idxs, holm_bonferroni_adjust(ft_p), sidak_adjust(ft_p), holm_bonferroni_adjust(fp_p), strict=True):
            comparisons[i]["paper_clustered"]["paired_t_p_holm_family"] = float(f"{th:.6g}")
            comparisons[i]["paper_clustered"]["paired_t_p_sidak_family"] = float(f"{ts:.6g}")
            comparisons[i]["paper_clustered"]["sign_flip_perm_p_holm_family"] = float(f"{ph:.6g}")

    # Paper-clustered paired tests on cited-page verbatim quote verification!
    quote_pairs_spec = [
        ("qwen4_35b_verify", "qwen4_35b"),
        ("qwen4_35b_verify", "deepseek-v4.1-flash_16k"),
        ("qwen4_35b_verify", "glm-5.3-flash"),
        ("qwen4_35b_verify", "gpt-oss-120b"),
        ("glm-5.3-flash", "deepseek-v4.1-flash_16k"),
        ("glm-5.3-flash", "gpt-oss-120b"),
        ("glm-5.3-flash", "qwen4_35b"),
        ("deepseek-v4.1-flash_16k", "gpt-oss-120b"),
        ("qwen4_35b", "gpt-oss-120b"),
    ]
    quote_comparisons: list[dict[str, Any]] = []
    for a, b in quote_pairs_spec:
        if a not in model_summaries or b not in model_summaries:
            continue
        qa_p = model_summaries[a]["quote_per_paper"]
        qb_p = model_summaries[b]["quote_per_paper"]
        both_pids = [p for p in common_pids if qa_p["page_n"].get(p, 0.0) > 0 and qb_p["page_n"].get(p, 0.0) > 0]
        res = paper_cluster_paired_test(
            [qa_p["page_k"][p] for p in both_pids],
            [qa_p["page_n"][p] for p in both_pids],
            [qb_p["page_k"][p] for p in both_pids],
            [qb_p["page_n"][p] for p in both_pids],
        )
        quote_comparisons.append({"pair": f"{a} vs {b}", "paper_clustered_cited_page_quotes": res})
    if quote_comparisons:
        qt_p = [q["paper_clustered_cited_page_quotes"]["paired_t_p"] for q in quote_comparisons]
        qp_p = [q["paper_clustered_cited_page_quotes"]["sign_flip_perm_p"] for q in quote_comparisons]
        for q, th, ph in zip(quote_comparisons, holm_bonferroni_adjust(qt_p), holm_bonferroni_adjust(qp_p), strict=True):
            q["paper_clustered_cited_page_quotes"]["paired_t_p_holm"] = float(f"{th:.6g}")
            q["paper_clustered_cited_page_quotes"]["sign_flip_perm_p_holm"] = float(f"{ph:.6g}")

    # PDF-only vs All-gold sensitivity delta across all LLMs
    llm_names = [n for n in model_summaries if n != "regex"]
    pdf_vs_all_sensitivity = {}
    for m in llm_names:
        all_eval = evaluate_run_dir(runs_root / m, gold, docs, common_pids, pdf_only_mode=False)
        pdf_vs_all_sensitivity[m] = {
            "pdf_only_ratio_acc": model_summaries[m]["paper_clustered_core_11"]["ratio_accuracy"],
            "all_gold_incl_code_ratio_acc": all_eval["paper_clustered_core_11"]["ratio_accuracy"],
            "rationale_pdf_only": model_summaries[m]["per_field"]["rationale"]["accuracy"],
            "rationale_all_gold": all_eval["per_field"]["rationale"]["accuracy"],
            "judge_models_pdf_only_f1": model_summaries[m]["per_field"]["judge_models"].get("mean_f1"),
            "judge_models_all_gold_f1": all_eval["per_field"]["judge_models"].get("mean_f1"),
        }

    summary = {
        "n_common_papers": len(common_pids),
        "n_gold_setups_in_common_papers": sum(len(gold[p]) for p in common_pids),
        "common_paper_ids": [f"P{p}" for p in common_pids],
        "corpus_selection_bias": selection_bias,
        "majority_lopo_baseline": majority["per_field"],
        "majority_lopo_summary": {
            "paper_clustered_10cat": majority["paper_clustered_10cat"],
            "pooled_10cat_naive_iid": majority["pooled_10cat_naive_iid"],
        },
        "models": {
            k: {
                kk: vv for kk, vv in v.items()
                if kk not in ("per_paper_match", "per_paper_details", "quote_per_paper")
            }
            for k, v in model_summaries.items()
        },
        "paired_comparisons": comparisons,
        "quote_verification_paired_comparisons": quote_comparisons,
        "pdf_vs_code_sensitivity": pdf_vs_all_sensitivity,
    }
    out_summary = ROOT / "results" / "benchmark_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2) + "\n")
    out_details = ROOT / "results" / "benchmark_per_paper_details.json"
    out_details.write_text(
        json.dumps({k: v["per_paper_details"] for k, v in model_summaries.items()}, indent=2) + "\n"
    )
    print(f"\nWrote {out_summary} and {out_details}")


if __name__ == "__main__":
    main()
