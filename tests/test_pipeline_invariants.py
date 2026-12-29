"""Unit tests, plant-one-fault invariant checks, and raw-to-report parity tests for #every-jury-ever.

Run with: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import re
import sys
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "schema"))
sys.path.insert(0, str(ROOT / "scripts"))

HAS_GOLD_CSV = (ROOT / "data/pilot_annotations.csv").exists()
HAS_EXERCISE_PDFS = (ROOT / "data/pdfs/P5.pdf").exists() and (ROOT / "data/pdfs/P14.pdf").exists()
HAS_ALL_STAGED_PDFS = all(
    (ROOT / f"data/pdfs/P{pid}.pdf").exists() for pid in ("3", "4", "5", "8", "12", "13", "14", "16", "25", "43")
)
HAS_SLACK_DRAFT = (ROOT / "docs/slack_update_draft.md").exists()

from eval_metrics import (
    bonett_price_paired_diff_ci,
    clopper_pearson_ci,
    cohens_kappa,
    evaluate_paper_full,
    evaluate_setup_pair,
    fisher_exact_two_sided,
    gwets_ac1,
    holm_bonferroni_adjust,
    macro_f1,
    match_setups_bipartite,
    mcnemar_exact_pvalue,
    paper_cluster_paired_test,
    paper_cluster_ratio_ci,
    sidak_adjust,
    student_t_crit,
    student_t_pvalue_two_sided,
    verify_evidence_spans,
    wilson_ci,
)
from gold_loader import (
    extract_model_tokens,
    load_gold_rows,
    norm_jury_strict_and_broad,
    norm_labeling_set,
    norm_rationale_gold,
    norm_yn,
    paper_only_text,
)
from judge_schema import (
    EveryJuryEverPaperRecord,
    JudgeConfig,
    JudgeModelInfo,
    LlmScoringSetup,
    UnreadableVerdicts,
    export_json_schema,
)
from pdf_context import build_paper_context, extract_pdf_pages
from pilot_extract_and_eval import _post_fix_common_schema_slips
from regex_baseline import extract_with_regex_baseline


def _minimal_setup(**overrides) -> LlmScoringSetup:
    base = dict(
        setup_id="s1",
        task_description="grade answers",
        task_domain="qa",
        panel_topology="single_judge",
        is_multi_model_jury=False,
        uses_multi_call_aggregation=False,
        is_jury=False,
        labeling_type="binary",
        output_format="json",
        judges=[JudgeConfig(model_info=JudgeModelInfo(name="GPT-4o"))],
    )
    base.update(overrides)
    return LlmScoringSetup(**base)


class TestSchemaInvariants(unittest.TestCase):
    def test_schema_export_and_exercises_valid_with_quote_verification(self) -> None:
        out = ROOT / "schema" / "every_jury_ever_v0.2.schema.json"
        export_json_schema(out)
        self.assertTrue(out.exists())
        self.assertGreater(out.stat().st_size, 10_000)

        md = (ROOT / "examples" / "draft_doc_json_exercises.md").read_text()
        blocks = re.findall(r"```json\s*(\{.*?\})\s*```", md, flags=re.DOTALL)
        self.assertEqual(len(blocks), 2, "Expected 2 JSON exercises (P5 and P14)")

        pdf_map = {0: ROOT / "data/pdfs/P5.pdf", 1: ROOT / "data/pdfs/P14.pdf"}
        for idx, blk in enumerate(blocks):
            rec = EveryJuryEverPaperRecord.model_validate(json.loads(blk))
            self.assertEqual(rec.total_judge_setups_in_paper, len(rec.llm_scoring_setups))
            if HAS_EXERCISE_PDFS:
                doc = extract_pdf_pages(pdf_map[idx], str(idx))
                q_audit = verify_evidence_spans(rec, doc.pages)
                self.assertEqual(
                    q_audit["n_verified_on_page"],
                    q_audit["n_spans"],
                    f"Exercise {idx} has unverified quote(s): {q_audit}",
                )

    def test_plant_one_fault_schema_validators(self) -> None:
        with self.assertRaises(ValidationError):
            EveryJuryEverPaperRecord(
                paper_id="P_test",
                paper_title="Test",
                paper_type="meta_eval",
                total_judge_setups_in_paper=1,
                llm_scoring_setups=[_minimal_setup(setup_id="a"), _minimal_setup(setup_id="b")],
            )
        with self.assertRaises(ValidationError):
            UnreadableVerdicts(count=5, total_calls=4, handling="dropped")
        with self.assertRaises(ValidationError):
            UnreadableVerdicts(count=1, total_calls=1416, rate=0.05, handling="dropped")
        with self.assertRaises(ValidationError):
            _minimal_setup(panel_topology="single_judge", is_multi_model_jury=True, is_jury=True)
        with self.assertRaises(ValidationError):
            _minimal_setup(panel_topology="multi_model_jury", is_multi_model_jury=True, is_jury=False)

    def test_post_fix_rescue_counter_telemetry(self) -> None:
        clean = {
            "paper_id": "P_clean",
            "paper_title": "Clean",
            "paper_type": "meta_eval",
            "total_judge_setups_in_paper": 1,
            "llm_scoring_setups": [_minimal_setup().model_dump()],
            "evidence": [{"field": "x", "page_number": 1, "location": "p.1", "quote": "verbatim quote here"}],
        }
        _, r_clean = _post_fix_common_schema_slips(clean)
        self.assertEqual(sum(r_clean.values()), 0)

        slipped = {
            "paper_id": "P_slip",
            "paper_title": "Slipped",
            "paper_type": "meta_eval",
            "total_judge_setups_in_paper": 1,
            "llm_scoring_setups": [
                {
                    **_minimal_setup(panel_topology="multi_model_jury", is_multi_model_jury=True, is_jury=True).model_dump(),
                    "is_multi_model_jury": False,
                    "is_jury": False,
                    "judges": [
                        {
                            **JudgeConfig(model_info=JudgeModelInfo(name="GPT-4o")).model_dump(),
                            "unreadable_verdicts": {"count": 1, "total_calls": 100, "rate": 0.5, "handling": "dropped"},
                        }
                    ],
                },
                _minimal_setup(setup_id="s2").model_dump(),
            ],
            "evidence": [{"field": "x", "page_number": 1, "location": "p.1", "quote": "hi"}],
        }
        fixed, r_slip = _post_fix_common_schema_slips(slipped)
        self.assertEqual(r_slip["total_setups_bumped"], 1)
        self.assertEqual(r_slip["topology_jury_synced"], 1)
        self.assertEqual(r_slip["is_jury_synced"], 1)
        self.assertEqual(r_slip["unreadable_rate_fixed"], 1)
        self.assertEqual(r_slip["short_quotes_dropped"], 1)
        self.assertIsInstance(EveryJuryEverPaperRecord.model_validate(fixed), EveryJuryEverPaperRecord)


class TestGoldLoaderInvariants(unittest.TestCase):
    @unittest.skipUnless(HAS_GOLD_CSV, "requires local working-group annotation sheet CSV")
    def test_csv_load_drops_blank_p47_rows(self) -> None:
        gold = load_gold_rows(ROOT / "data/pilot_annotations.csv")
        self.assertEqual(len(gold), 47)
        self.assertEqual(len(gold["47"]), 2, "Must drop the 3 trailing blank rows with pid=47!")
        self.assertEqual(sum(len(v) for v in gold.values()), 81)

    @unittest.skipUnless(HAS_GOLD_CSV, "requires local working-group annotation sheet CSV")
    def test_zero_silent_other_zero_empty_models_and_tokenizer_idempotency(self) -> None:
        gold = load_gold_rows(ROOT / "data/pilot_annotations.csv")
        all_tokens: set[str] = set()
        for pid, rows in gold.items():
            for row in rows:
                for fname in (
                    "paper_type", "is_jury_broad", "uses_examples",
                    "uses_reference_answers", "uses_rubric", "has_validation",
                    "has_human_baseline", "has_automatic_baseline",
                ):
                    val = getattr(row, fname)
                    self.assertNotEqual(val, "other", f"Unexpected 'other' in P{pid}[{row.row_index}].{fname}")
                if row.raw["Model(s)"].strip():
                    self.assertTrue(
                        len(row.models_all) > 0,
                        f"Empty parsed model tokens for P{pid}[{row.row_index}]: {row.raw['Model(s)'][:80]}",
                    )
                    all_tokens |= set(row.models_all)
        # Idempotency: extract_model_tokens(tok) == {tok} for EVERY canonical token (fixes gpt-oss bug!)
        for tok in sorted(all_tokens):
            self.assertEqual(extract_model_tokens(tok), {tok}, f"Non-idempotent model token: {tok!r}")

    def test_specific_audit_regression_cases(self) -> None:
        if HAS_GOLD_CSV:
            gold = load_gold_rows(ROOT / "data/pilot_annotations.csv")
            # P21[0] is same-model MAD (PDF p.3: 'Within each run, the same model performs all judge roles')
            self.assertEqual(gold["21"][0].is_jury_strict, "no")
            self.assertEqual(gold["16"][0].is_jury_strict, "yes")
            self.assertEqual(gold["28"][0].is_jury_strict, "yes")
            self.assertEqual(gold["41"][0].is_jury_strict, "no")
            self.assertEqual(gold["41"][1].is_jury_strict, "no")

            # P15[0] primary labeling must be absolute_score (not binary), P19[0] must not leak setup 2!
            self.assertEqual(gold["15"][0].labeling_primary, "absolute_score")
            self.assertEqual(gold["15"][0].labeling_set, frozenset({"absolute_score", "binary"}))
            self.assertEqual(gold["19"][0].labeling_primary, "pairwise")
            self.assertEqual(gold["19"][0].labeling_set, frozenset({"pairwise"}))

        # Unicode non-breaking hyphen (U+2011, emitted by gpt-oss-120b) + llama3.2 normalization + gpt-oss idempotency
        self.assertEqual(extract_model_tokens("GPT\u20114o and Llama\u20113.1\u201170B\u2011Instruct"), {"gpt-4o", "llama-3.1"})
        self.assertEqual(extract_model_tokens("gpt-oss"), {"gpt-oss"})
        self.assertEqual(extract_model_tokens("llama3.2"), {"llama-3.2"})

        # paper_only_text strips 'Paper gives no settings; code:' and 'Code: score mode runs ...'
        self.assertNotIn("0.0", paper_only_text("DeepSeek V4 Flash. Paper gives no settings; code: temperature 0.0"))
        self.assertNotIn("gpt-4o", paper_only_text("Paper states gpt-4-turbo. But:\n\nCode: score mode runs gpt-4o"))
        self.assertEqual(paper_only_text("From code: gpt-4-turbo-2024-04-09"), "")

        # Prior audit regressions preserved
        self.assertEqual(
            norm_rationale_gold("Not reported; the prompt asks for a verdict with a brief reason; has rationale"),
            "requested",
        )
        self.assertEqual(norm_rationale_gold('tagged verdict and score ("Judgement", Risk Score), reasoning included'), "requested")
        self.assertEqual(
            norm_rationale_gold("Paper: not reported. (code) JSON with label and short reasoning; has rationale", pdf_only=True),
            "code_only",
        )
        self.assertEqual(norm_rationale_gold("Numerical scores; exact serialization and rationale requirements NR"), "missing")
        _, p20_set = norm_labeling_set("binary (Attack Success/ Failure), 5 level ordinal risk, ten point risk score")
        self.assertIn("absolute_score", p20_set)
        self.assertEqual(norm_yn("NA"), "unclear")
        p46_raw = "gpt-oss-120b (Sec. 5.2)\nCode differs: the default is gpt-4o"
        self.assertEqual(extract_model_tokens(p46_raw, strip_code_conflicts=True), {"gpt-oss"})
        j3 = norm_jury_strict_and_broad("Y: 5 samples from the same model at temp 0.7, combined by majority vote")
        self.assertEqual((j3["broad"], j3["strict_multi_model"]), ("yes", "no"))


class TestStatsAndAntiCheatingInvariants(unittest.TestCase):
    def test_exact_stats_float64_clustered_and_fwer(self) -> None:
        lo_w, hi_w = wilson_ci(9, 10)
        self.assertTrue(0.55 < lo_w < 0.65 and 0.96 < hi_w < 0.995)
        lo_cp, hi_cp = clopper_pearson_ci(9, 10)
        self.assertAlmostEqual(lo_cp, 0.5550, places=3)
        self.assertAlmostEqual(hi_cp, 0.9975, places=3)
        self.assertAlmostEqual(mcnemar_exact_pvalue(0, 10), 2.0 * (0.5**10), places=12)
        self.assertAlmostEqual(mcnemar_exact_pvalue(3, 3), 1.0, places=12)
        diff, blo, bhi = bonett_price_paired_diff_ci(15, 8, 1, 6)
        self.assertAlmostEqual(diff, 7.0 / 30.0, places=12)
        self.assertTrue(blo > 0.0 and bhi < 1.0)

        # Exact Student-t critical value (never Gaussian 1.96!) & p-value
        self.assertAlmostEqual(student_t_crit(31, alpha=0.05), 2.0395134, places=5)
        self.assertAlmostEqual(student_t_crit(5, alpha=0.05), 2.5705818, places=5)
        self.assertAlmostEqual(student_t_pvalue_two_sided(student_t_crit(31), 31), 0.05, places=6)

        # Exact Fisher 2x2 test (known table [[12, 20], [12, 3]] -> p = 0.01136)
        self.assertAlmostEqual(fisher_exact_two_sided(12, 20, 12, 3), 0.0113615, places=5)

        # Holm-Bonferroni & Sidak step-down FWER
        pvals = [0.001, 0.02, 0.04, 0.5]
        self.assertEqual([round(x, 6) for x in holm_bonferroni_adjust(pvals)], [0.004, 0.06, 0.08, 0.5])
        s_adj = sidak_adjust(pvals)
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(s_adj, holm_bonferroni_adjust(pvals), strict=True)))

        # Paper-clustered DEFF plant-one-fault: perfectly correlated clusters (10/10 vs 0/10) must yield DEFF >> 1!
        ks = [10.0] * 10 + [0.0] * 10
        ns = [10.0] * 20
        cl = paper_cluster_ratio_ci(ks, ns, n_boot=1000)
        self.assertGreater(cl["design_effect_deff"], 8.0)
        self.assertGreater(cl["cluster_t_ci95"][1] - cl["cluster_t_ci95"][0], 0.40)

        # Paired cluster test on identical inputs -> p=1.0; non-finite input -> raises ValueError
        same = paper_cluster_paired_test(ks, ns, ks, ns, n_boot=500, n_perm=500)
        self.assertEqual(same["paired_t_p"], 1.0)
        self.assertEqual(same["sign_flip_perm_p"], 1.0)
        with self.assertRaises(ValueError):
            paper_cluster_paired_test([float("nan"), 1.0], [2.0, 2.0], [1.0, 1.0], [2.0, 2.0])

        yt = ["yes"] * 18 + ["no"] * 2
        yp = ["yes"] * 19 + ["no"] * 1
        self.assertGreater(gwets_ac1(yt, yp), 0.80)
        self.assertGreater(cohens_kappa(yt, yp), 0.50)
        self.assertAlmostEqual(macro_f1(["a", "b"], ["a", "b"]), 1.0, places=12)

    @unittest.skipUnless(HAS_GOLD_CSV, "requires local working-group annotation sheet CSV")
    def test_plant_one_fault_paper_type_and_hallucinated_setups(self) -> None:
        gold = load_gold_rows(ROOT / "data/pilot_annotations.csv")
        checks = evaluate_setup_pair(gold["5"][0], _minimal_setup(), rec_paper_type="both")
        self.assertFalse(checks["paper_type"]["match"], "paper_type='both' must NOT get free credit on meta_eval!")
        rec = EveryJuryEverPaperRecord(
            paper_id="P5",
            paper_title="CodeJudgeBench",
            paper_type="meta_eval",
            total_judge_setups_in_paper=5,
            llm_scoring_setups=[
                _minimal_setup(setup_id=f"s{i}", labeling_type="pairwise", judges=[JudgeConfig(model_info=JudgeModelInfo(name="Gemini-2.5-Pro"))])
                for i in range(5)
            ],
        )
        ev = evaluate_paper_full(gold["5"], rec)
        self.assertAlmostEqual(ev["setup_precision"], 0.2, places=4)
        self.assertFalse(ev["primary_fallback_used"])

        s_dump = _minimal_setup(
            judges=[
                JudgeConfig(model_info=JudgeModelInfo(name=m))
                for m in ["Gemini-2.5-Pro", "GPT-4o", "Claude-Sonnet-4.5", "Llama-3.1", "Qwen3", "Mistral", "Gemma-3", "DeepSeek-R1", "Grok-4", "Kimi"]
            ]
        )
        chk_dump = evaluate_setup_pair(gold["5"][0], s_dump, rec_paper_type="meta_eval")
        self.assertAlmostEqual(chk_dump["judge_models"]["recall"], 1.0, places=4)
        self.assertLess(chk_dump["judge_models"]["f1"], 0.25)
        self.assertFalse(chk_dump["judge_models"]["match"])

    @unittest.skipUnless(HAS_GOLD_CSV, "requires local working-group annotation sheet CSV")
    def test_bipartite_matching_multi_row_p14(self) -> None:
        gold = load_gold_rows(ROOT / "data/pilot_annotations.csv")["14"]
        self.assertEqual(len(gold), 2)
        s0 = _minimal_setup(setup_id="audit", labeling_type="categorical_or_multiclass", task_description="audit trajectories pass fail insufficient", judges=[JudgeConfig(model_info=JudgeModelInfo(name="Claude Opus 5.5"))])
        s1 = _minimal_setup(setup_id="native", labeling_type="binary", task_description="native benchmark assertions retail", judges=[JudgeConfig(model_info=JudgeModelInfo(name="GPT-5 Mini"))])
        matches = match_setups_bipartite(gold, [s0, s1])
        self.assertEqual([(g, p) for g, p, _ in matches], [(0, 1), (1, 0)])


class TestFullContextAppendixRecall(unittest.TestCase):
    @unittest.skipUnless(HAS_ALL_STAGED_PDFS, "requires local staged PDFs under data/pdfs/")
    def test_all_10_staged_pdfs_preserve_gold_pages_without_truncation(self) -> None:
        # Checks ALL 10 staged PDFs (including P4 173.9k chars, P3, P12, P16!) at default max_chars=200_000
        checks = {
            "3": "temperature of 0.7",
            "4": "pairwise main-argument overlap judgment",
            "5": "[[a>b]]",
            "8": "semantic equivalence judge",
            "12": "hack",
            "13": "gpt-4.1",
            "14": "content filter",
            "16": "comparative",
            "25": "success or failure",
            "43": "figure 11",
        }
        self.assertEqual(len(checks), 10)
        for pid, kw in checks.items():
            doc = extract_pdf_pages(ROOT / f"data/pdfs/P{pid}.pdf", pid)
            ctx = build_paper_context(doc)
            self.assertFalse(ctx["truncated"], f"P{pid} unexpectedly truncated at default max_chars!")
            self.assertIn(kw, ctx["context"].lower(), f"P{pid} missing critical gold keyword {kw!r}!")
            rec = extract_with_regex_baseline(doc)
            self.assertIsInstance(rec, EveryJuryEverPaperRecord)


class TestRawToReportParityAndVoice(unittest.TestCase):
    def test_report_and_slack_draft_match_benchmark_summary_json(self) -> None:
        s = json.loads((ROOT / "results" / "benchmark_summary.json").read_text())
        report = (ROOT / "results" / "pilot_benchmark_report.md").read_text()
        slack = (ROOT / "docs" / "slack_update_draft.md").read_text() if HAS_SLACK_DRAFT else None

        if slack is not None:
            # Zero em dashes and zero exclamation marks in Slack draft, plus key links/scope
            self.assertNotIn("\u2014", slack, "Slack draft must contain zero em dashes!")
            self.assertNotIn("!", slack, "Slack draft must contain zero exclamation marks!")
            self.assertIn("32-paper", slack)
            self.assertIn("https://github.com/thylinao1/every-jury-ever-pilot", slack)

        # Check exact corpus counts
        sb = s["corpus_selection_bias"]
        self.assertIn(f"{sb['included_32_papers']['n_multi_setup_papers']} multi-setup", report)
        self.assertIn(f"{sb['included_32_papers']['n_single_setup_papers']} single-setup", report)
        self.assertIn(f"{sb['all_47_papers']['n_code_sourced_tracked7']}/47", report)

        # Check exact model ratio accuracies & quote rates against JSON
        for rn in ("regex", "qwen4_35b", "qwen4_35b_verify", "gpt-oss-120b", "deepseek-v4.1-flash_16k"):
            m = s["models"][rn]
            acc_pct = f"{100.0 * m['paper_clustered_core_11']['ratio_accuracy']:.1f}%"
            self.assertIn(acc_pct, report, f"Report missing exact ratio accuracy {acc_pct} for {rn}")

        # Check deepseek_16k symmetric 3-way taxonomy parity in report
        et = s["models"]["deepseek-v4.1-flash_16k"]["error_taxonomy_11core_symmetric"]
        self.assertEqual(
            et["true_extractor_error"] + et["gold_or_schema_ambiguity"] + et["pdf_vs_code_gap"],
            et["total_disagreements"],
        )
        self.assertIn(f"{et['true_extractor_error']}/{et['total_disagreements']}", report, "report missing true error count")
        self.assertIn(f"{et['gold_or_schema_ambiguity']}/{et['total_disagreements']}", report, "report missing ambiguity count")
        self.assertIn(f"{et['pdf_vs_code_gap']}/{et['total_disagreements']}", report, "report missing code gap count")

        # Check no survivorship bias in deepseek 8k (setup F1 must be <= deepseek 16k!)
        self.assertLess(
            s["models"]["deepseek-v4.1-flash"]["setup_detection"]["mean_f1"],
            s["models"]["deepseek-v4.1-flash_16k"]["setup_detection"]["mean_f1"],
        )


if __name__ == "__main__":
    unittest.main()
