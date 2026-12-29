# Draft JSON Schema Exercises for `#every-jury-ever` Google Doc

> **Status:** Schema-validated, PDF-quote-verified worked exercises for EvalEval `#every-jury-ever` (`Row 5: CodeJudgeBench` and `Row 14: TRACE`).
>
> Both examples below have been independently audited against the full paper PDFs (`data/pdfs/P5.pdf`, `data/pdfs/P14.pdf`) and validated against the EEE v0.4.0-aligned `schema/every_jury_ever_v0.2.schema.json` (`schema/judge_schema.py`), including deterministic quote verification against the raw PDF page text. They target two papers not yet completed in the Google Doc (`Row 5: CodeJudgeBench` and `Row 14: TRACE`) and surface concrete schema edge cases from the Dec 4 and Dec 9 syncs.

---

## Exercise 1: Row 5 - CodeJudgeBench: Benchmarking LLM-as-a-Judge for Coding Tasks (Jiang et al., ACL 2026)

- **Paper URL:** `https://aclanthology.org/2026.acl-long.888/`
- **Code URL:** `https://github.com/hongcha0/CodeJudgeBench`
- **Schema edge cases surfaced:**
  1. **Order-swap vs. multi-model jury ambiguity:** Section 4.1 (p. 4) evaluates each candidate pair twice with swapped A/B positions and averages accuracy. Sheet Row 5 marks `Is jury? = N`, while Row 13 (`Behind Aggregate Scores`) marks the same 2-call order-swap averaging as `Is jury? = Y`. Separating `panel_topology` (`multi_judge_comparison`), `is_multi_model_jury` (`false`), and `uses_multi_call_aggregation` (`true`, with `aggregation: {method: "average", over: "orderings", n: 2, order_handling: "swapped_both"}`) resolves this cleanly.
  2. **Meta-eval comparing 26 judges plus a pointwise ablation:** Table 3 (p. 5) evaluates 26 separate judge models across 4 categories (8 proprietary, 6 open non-thinking, 12 open thinking) rather than aggregating them into a jury, and Table 4 (p. 6) adds a distinct pointwise setup (Ice-Score & CodeJudge prompting) on CodeGen. Including both setups keeps `total_judge_setups_in_paper` (`2`) consistent with `len(llm_scoring_setups)` (`2`).
  3. **Self-generated reference answer:** Appendix G (pp. 19–21) asks general LLMs to write their own answer before comparing A and B, so `uses_reference_answers` is `"no"` externally even though the prompt elicits an internal self-generated reference.

```json
{
  "schema_version": "0.2.0-draft",
  "paper_id": "2026.acl-long.888",
  "paper_title": "CodeJudgeBench: Benchmarking LLM-as-a-Judge for Coding Tasks",
  "paper_authors_year": "Jiang et al., 2026",
  "paper_url": "https://aclanthology.org/2026.acl-long.888/",
  "code_url": "https://github.com/hongcha0/CodeJudgeBench",
  "paper_type": "meta_eval",
  "total_judge_setups_in_paper": 2,
  "llm_scoring_setups": [
    {
      "setup_id": "main_pairwise_benchmark_26_judges",
      "judge_use": "meta_evaluation",
      "task_description": "Pick the functionally correct code solution, code repair, or unit test out of two LLM-generated candidates (5,352 pairs across CodeGen, CodeRepair, and TestGen).",
      "task_domain": "Coding (LiveCodeBench competitive programming: CodeGen, CodeRepair, TestGen)",
      "panel_topology": "multi_judge_comparison",
      "is_multi_model_jury": false,
      "uses_multi_call_aggregation": true,
      "is_jury": false,
      "labeling_type": "pairwise",
      "labeling_scale_details": "Forced-choice pairwise preference (A vs. B, no ties allowed)",
      "label_postprocessing": null,
      "output_format": "free_text_with_tag",
      "output_format_details": "Self-generated solution + explanation ending in [[A>B]] or [[B>A]]",
      "judges": [
        {
          "model_info": {
            "name": "Gemini-2.5-Pro",
            "id": null,
            "developer": "Google",
            "inference_platform": null,
            "inference_engine": null,
            "deployment_type": "externally_managed",
            "model_availability": "closed_weights",
            "is_finetuned_judge": false
          },
          "served_model_id": null,
          "judged_at": null,
          "generation_args": {
            "temperature": null,
            "top_p": null,
            "top_k": null,
            "max_tokens": null,
            "reasoning": true,
            "reasoning_effort": null,
            "verbosity": null,
            "max_reasoning_tokens": null,
            "seed": null
          },
          "generation_args_status": {
            "temperature": { "status": "not_reported", "source": "paper" },
            "max_tokens": { "status": "not_reported", "source": "paper" }
          },
          "weight": null,
          "calls_per_item": 2,
          "items_per_call": 1,
          "unreadable_verdicts": null,
          "input_prompt": null
        }
      ],
      "shared_input_prompt": {
        "status": "full_provided",
        "system_prompt": null,
        "template_text": null,
        "template_sha256": null,
        "source_ref": "Appendix G (pp. 19-21: Pairwise LLM-as-a-Judge Prompts for CodeGen, CodeRepair, and TestGen)",
        "rationale": "requested",
        "uses_few_shot_examples": "no",
        "n_shots": 0,
        "uses_reference_answers": "no",
        "prompt_origin": "adopted"
      },
      "aggregation": {
        "method": "average",
        "over": "orderings",
        "n": 2,
        "order_handling": "swapped_both",
        "disagreement_handling": "Accuracy averaged over both position orderings (Correct@A and Correct@B).",
        "notes": "Sec. 4.1 (p. 4): each sample pair is evaluated twice with the good candidate placed alternately in position A and position B."
      },
      "rubric": {
        "has_rubric": "yes",
        "completeness": "full_given",
        "structure": "flat",
        "source": "adopted",
        "is_validated": "no",
        "details": "Adopted from Tan et al. (2025); checks correctness against the judge's self-generated answer plus helpfulness, relevance, conciseness, creativity/novelty, and missing important information."
      },
      "calibration": {
        "is_calibrated": "no",
        "method": null,
        "validation_separated_from_calibration": "not_applicable"
      },
      "validation": {
        "has_validation": "yes",
        "checks_performed": [
          "accuracy_vs_livecodebench_unit_tests",
          "position_swap_consistency",
          "code_perturbation_stress_tests",
          "pointwise_vs_pairwise_comparison",
          "best_of_n_scaling_check"
        ],
        "notes": "Benchmarked 26 LLM-as-a-Judge models (Table 3, p. 5) against LiveCodeBench unit-test ground truth; Gemini-2.5-Pro achieved top overall avg accuracy (82.12%)."
      },
      "expert_baseline": {
        "status": "not_reported",
        "n_items": null,
        "sampling_method": "not_reported",
        "annotators": null,
        "rater_blinding": "not_reported",
        "adjudication_method": null,
        "agreement_statistic": null,
        "judge_human_agreement": null,
        "human_human_agreement": "not_reported",
        "judge_pass_rate": null,
        "human_pass_rate": null,
        "same_input_as_judge": "not_reported",
        "validation_separated_from_tuning": "not_applicable",
        "notes": "Ground truth is programmatic (LiveCodeBench unit tests and ground-truth outputs), not human annotation."
      },
      "automatic_baseline": {
        "status": "reported",
        "baseline_types": ["programmatic_or_unit_tests", "alternative_llm_judge"],
        "models_or_tools": [
          "LiveCodeBench unit tests",
          "25 other LLM judges in Table 3 (Claude-4-Sonnet, Claude-4-Opus, QwQ-32B, Qwen3-32B, AceReason-Nemotron-14B, RM-R1-32B, Prometheus-14B, Skywork-Critic-70B, etc.)"
        ],
        "notes": "Also compared against pointwise prompting (Ice-Score, CodeJudge) in Table 4 (p. 6)."
      },
      "judge_generated_evaluated_data": "partial",
      "judgments_reused_from_prior_work": false,
      "additional_details": {
        "models_benchmarked_total": "26",
        "self_generated_reference": "true (general LLM prompt asks judge to write its own answer before comparing A and B)",
        "self_preference_note": "Gemini-2.5-Pro, Gemini-2.5-Flash, Claude-3.7-Sonnet, Claude-4-Sonnet, and Claude-4-Opus also generated candidate code responses (Sec. 3.4, p. 4).",
        "code_default_decoding_note": "Paper PDF omits decoding hyperparameters (generation_args_status.source='paper'); public repo hongcha0/CodeJudgeBench/run.py (L61-62) sets CLI defaults --temperature 0.6 and --top_p 0.95."
      }
    },
    {
      "setup_id": "pointwise_ablation_ice_score_codejudge",
      "judge_use": "meta_evaluation",
      "task_description": "Pointwise scoring (Ice-Score) and binary good/bad grading (CodeJudge) of individual CodeGen candidate solutions, compared against pairwise prompting (Table 4, p. 6).",
      "task_domain": "Coding (LiveCodeBench CodeGen)",
      "panel_topology": "multi_judge_comparison",
      "is_multi_model_jury": false,
      "uses_multi_call_aggregation": false,
      "is_jury": false,
      "labeling_type": "absolute_score",
      "labeling_scale_details": "Ice-Score scalar score and CodeJudge binary good/bad label; ties between two candidates broken uniformly at random.",
      "label_postprocessing": "Tied pointwise scores (~50% of pairs) converted to pairwise win/loss by random selection.",
      "output_format": "other",
      "output_format_details": "Follows official Ice-Score (Zhuo, 2024) and CodeJudge (Tong and Zhang, 2024) prompting formats.",
      "judges": [
        {
          "model_info": {
            "name": "QwQ-32B",
            "id": null,
            "developer": "Alibaba / Qwen",
            "inference_platform": null,
            "inference_engine": null,
            "deployment_type": "unknown",
            "model_availability": "open_weights",
            "is_finetuned_judge": false
          },
          "served_model_id": null,
          "judged_at": null,
          "generation_args": {
            "temperature": null,
            "top_p": null,
            "top_k": null,
            "max_tokens": null,
            "reasoning": true,
            "reasoning_effort": null,
            "verbosity": null,
            "max_reasoning_tokens": null,
            "seed": null
          },
          "generation_args_status": {
            "temperature": { "status": "not_reported", "source": "paper" }
          },
          "weight": null,
          "calls_per_item": 1,
          "items_per_call": 1,
          "unreadable_verdicts": null,
          "input_prompt": null
        }
      ],
      "shared_input_prompt": {
        "status": "not_reported",
        "system_prompt": null,
        "template_text": null,
        "template_sha256": null,
        "source_ref": "Adopted from Ice-Score (Zhuo, 2024) and CodeJudge (Tong and Zhang, 2024); cited in Sec. 4.2 (p. 6)",
        "rationale": "not_stated",
        "uses_few_shot_examples": "not_reported",
        "n_shots": null,
        "uses_reference_answers": "no",
        "prompt_origin": "adopted"
      },
      "aggregation": {
        "method": "none",
        "over": "single_call",
        "n": 1,
        "order_handling": "not_applicable",
        "disagreement_handling": "Random tie-breaking when both candidates receive identical pointwise scores.",
        "notes": "Evaluated across 10 open-source reasoning judges in Table 4 (p. 6); ~50% tie rate."
      },
      "rubric": {
        "has_rubric": "not_reported",
        "completeness": "not_given",
        "structure": "not_reported",
        "source": "adopted",
        "is_validated": "not_reported",
        "details": "Prompt templates cited from Ice-Score and CodeJudge rather than printed in appendix."
      },
      "calibration": {
        "is_calibrated": "no",
        "method": null,
        "validation_separated_from_calibration": "not_applicable"
      },
      "validation": {
        "has_validation": "yes",
        "checks_performed": ["accuracy_vs_livecodebench_unit_tests", "tie_rate_analysis"],
        "notes": "Table 4 compares 10 open-source reasoning models under Ice-Score, CodeJudge, and Pairwise prompting."
      },
      "expert_baseline": {
        "status": "not_reported",
        "n_items": null,
        "sampling_method": "not_reported",
        "annotators": null,
        "rater_blinding": "not_reported",
        "adjudication_method": null,
        "agreement_statistic": null,
        "judge_human_agreement": null,
        "human_human_agreement": "not_reported",
        "judge_pass_rate": null,
        "human_pass_rate": null,
        "same_input_as_judge": "not_reported",
        "validation_separated_from_tuning": "not_applicable",
        "notes": null
      },
      "automatic_baseline": {
        "status": "reported",
        "baseline_types": ["programmatic_or_unit_tests", "alternative_llm_judge"],
        "models_or_tools": ["LiveCodeBench unit tests", "Pairwise prompting across same 10 reasoning models"],
        "notes": "QwQ-32B reaches 65.00% (Ice-Score) and 64.05% (CodeJudge) vs 76.89% pairwise."
      },
      "judge_generated_evaluated_data": "no",
      "judgments_reused_from_prior_work": false,
      "additional_details": {
        "models_benchmarked_in_table4": "10 open-source reasoning models"
      }
    }
  ],
  "evidence": [
    {
      "field": "llm_scoring_setups[0].aggregation",
      "page_number": 4,
      "location": "Page 4, Section 4.1 (Implementation Details)",
      "quote": "To mitigate the risk of random guessing, each sample pair is evaluated twice. The good response is alternately placed as the first (i.e., position A) and second (i.e., position B) candidate, and the results are averaged."
    },
    {
      "field": "llm_scoring_setups[0].shared_input_prompt.source_ref",
      "page_number": 19,
      "location": "Page 19, Appendix G (Pairwise LLM-as-a-Judge Prompt for CodeGen)",
      "quote": "Begin your evaluation by generating your own answer to the prompt. You must provide your answers before judging any answers."
    },
    {
      "field": "llm_scoring_setups[1].task_description",
      "page_number": 6,
      "location": "Page 6, Section 4.2 (Pointwise vs. Pairwise)",
      "quote": "We use the Ice-Score (Zhuo, 2024) prompt for the scoring approach and the CodeJudge (Tong and Zhang, 2024) prompt for the binary approach."
    }
  ],
  "extraction_notes": "Sheet Row 5 lists only Gemini-2.5-Pro (top model in Table 3, 82.12% avg); full paper benchmarks 26 separate pairwise judges (Table 3) plus a 10-model pointwise ablation (Table 4) and a Best-of-N pairwise check (Appendix B, Table 8)."
}
```

---

## Exercise 2: Row 14 - TRACE: Diagnosing Verifier Brittleness in Agentic Evaluation (Gaonkar, COLM 2026 Workshop)

- **Paper URL:** `https://arxiv.org/abs/2610.11678`
- **Code URL:** `https://github.com/RGaonkar/trace-verifier-stress-tests`
- **Schema edge cases surfaced:**
  1. **Three distinct judge setups (4 models) in one paper:** Setup 1 is `tau2-bench`'s native assertion verifier (`GPT-5 Mini` per paper, though the cited `tau2-bench` commit defaults to `gpt-4.1-2025-04-14` at `temperature=0` with prompt only in external code); Setup 2 is Study 2 / Section 4.2's single-call fixed-trajectory judge (`GPT-4.1 Mini`, 118 trajectories x 4 views = 472 calls); Setup 3 is Study 3's repeat-controlled audit judges (`Claude Opus 5.5` and `GPT-6.1 Sol`, 118 trajectories x 4 views x 3 calls = 1,416 calls per judge, 2,831/2,832 usable).
  2. **Repeat control vs. majority-vote jury:** Study 3 calls each judge 3 times per view (`calls_per_item: 3`) to measure identical-repeat call-to-call disagreement (`3.68%` = 13/353 for Claude Opus 5.5) rather than forming a majority-vote jury.
  3. **Exact denominator on `unreadable_verdicts` & abstention labels:** Explicitly includes an `"insufficient"` verdict category AND logs 1 empty Claude Opus 5.5 reply from a provider content filter (`count: 1`, `total_calls: 1416`, `rate: 0.000706` across all 4 views; `1/354 = 0.002825` on the Repeat view, with sensitivity bounds in Appendix E, p. 17).

```json
{
  "schema_version": "0.2.0-draft",
  "paper_id": "arXiv:2610.11678",
  "paper_title": "TRACE: Diagnosing Verifier Brittleness in Agentic Evaluation",
  "paper_authors_year": "Gaonkar, 2026",
  "paper_url": "https://arxiv.org/abs/2610.11678",
  "code_url": "https://github.com/RGaonkar/trace-verifier-stress-tests",
  "paper_type": "meta_eval",
  "total_judge_setups_in_paper": 3,
  "llm_scoring_setups": [
    {
      "setup_id": "tau2_native_nl_assertion_evaluator",
      "judge_use": "evaluation",
      "task_description": "Benchmark's built-in natural-language assertion evaluator on tau2-bench retail tasks; multiplies with database checks to produce 0/1 native task reward.",
      "task_domain": "Agentic tool use (tau2-bench airline and retail)",
      "panel_topology": "single_judge",
      "is_multi_model_jury": false,
      "uses_multi_call_aggregation": false,
      "is_jury": false,
      "labeling_type": "binary",
      "labeling_scale_details": "Binary per natural-language assertion; assertion component is 1 only if all assertions pass",
      "label_postprocessing": "Multiplied with deterministic database check to produce 0/1 task reward.",
      "output_format": "json",
      "output_format_details": "JSON with one entry per assertion and rationale (in cited tau2-bench code; not described in paper)",
      "judges": [
        {
          "model_info": {
            "name": "GPT-5 Mini",
            "id": "openai/gpt-5-mini",
            "developer": "OpenAI",
            "inference_platform": null,
            "inference_engine": null,
            "deployment_type": "externally_managed",
            "model_availability": "closed_weights",
            "is_finetuned_judge": false
          },
          "served_model_id": null,
          "judged_at": null,
          "generation_args": {
            "temperature": null,
            "top_p": null,
            "top_k": null,
            "max_tokens": null,
            "reasoning": null,
            "reasoning_effort": null,
            "verbosity": null,
            "max_reasoning_tokens": null,
            "seed": null
          },
          "generation_args_status": {
            "temperature": { "status": "not_reported", "source": "paper" },
            "reasoning_effort": { "status": "not_reported", "source": "paper" }
          },
          "weight": null,
          "calls_per_item": 1,
          "items_per_call": 1,
          "unreadable_verdicts": null,
          "input_prompt": null
        }
      ],
      "shared_input_prompt": {
        "status": "code_only",
        "system_prompt": null,
        "template_text": null,
        "template_sha256": null,
        "source_ref": "tau2-bench commit 1d244f5: src/tau2/evaluator/evaluator_nl_assertions.py (not in paper)",
        "rationale": "requested",
        "uses_few_shot_examples": "no",
        "n_shots": 0,
        "uses_reference_answers": "no",
        "prompt_origin": "adopted"
      },
      "aggregation": {
        "method": "none",
        "over": "single_call",
        "n": 1,
        "order_handling": "not_applicable",
        "disagreement_handling": null,
        "notes": "Single call per task; cited tau2-bench code defaults to gpt-4.1-2025-04-14 at temperature 0, whereas paper states GPT-5 Mini."
      },
      "rubric": {
        "has_rubric": "yes",
        "completeness": "not_given",
        "structure": "per_item_rules",
        "source": "adopted",
        "is_validated": "no",
        "details": "Task-specific natural-language assertions from tau2-bench."
      },
      "calibration": {
        "is_calibrated": "no",
        "method": null,
        "validation_separated_from_calibration": "not_applicable"
      },
      "validation": {
        "has_validation": "no",
        "checks_performed": [],
        "notes": "Used as the native reference reward; compared descriptively against Study 3 audit judges."
      },
      "expert_baseline": {
        "status": "not_reported",
        "n_items": null,
        "sampling_method": "not_reported",
        "annotators": null,
        "rater_blinding": "not_reported",
        "adjudication_method": null,
        "agreement_statistic": null,
        "judge_human_agreement": null,
        "human_human_agreement": "not_reported",
        "judge_pass_rate": null,
        "human_pass_rate": null,
        "same_input_as_judge": "not_reported",
        "validation_separated_from_tuning": "not_applicable",
        "notes": "No human ground truth collected."
      },
      "automatic_baseline": {
        "status": "reported",
        "baseline_types": ["alternative_llm_judge"],
        "models_or_tools": ["Claude Opus 5.5 (95% agreement, kappa 0.89)", "GPT-6.1 Sol (38% agreement, kappa 0.09)"],
        "notes": "Descriptive comparison against the full native reward (database + assertions)."
      },
      "judge_generated_evaluated_data": "no",
      "judgments_reused_from_prior_work": false,
      "additional_details": {
        "paper_vs_code_discrepancy": "Paper states GPT-5 Mini (App. E, p. 15); cited tau2-bench commit defaults to gpt-4.1-2025-04-14 at temperature 0."
      }
    },
    {
      "setup_id": "study2_sec4_single_call_fixed_trajectory_judge",
      "judge_use": "meta_evaluation",
      "task_description": "Single-call fixed-trajectory sensitivity check on 118 Study 2 trajectories across 4 views (original, identical repeat, tool-renamed, observation-reformatted; 472 total calls).",
      "task_domain": "Agentic tool use (tau2-bench airline and retail)",
      "panel_topology": "single_judge",
      "is_multi_model_jury": false,
      "uses_multi_call_aggregation": false,
      "is_jury": false,
      "labeling_type": "binary",
      "labeling_scale_details": "Pass / fail verdict per trajectory view",
      "label_postprocessing": null,
      "output_format": "not_reported",
      "output_format_details": "Not printed in paper",
      "judges": [
        {
          "model_info": {
            "name": "GPT-4.1 Mini",
            "id": "openai/gpt-4.1-mini",
            "developer": "OpenAI",
            "inference_platform": null,
            "inference_engine": null,
            "deployment_type": "externally_managed",
            "model_availability": "closed_weights",
            "is_finetuned_judge": false
          },
          "served_model_id": null,
          "judged_at": null,
          "generation_args": {
            "temperature": null,
            "top_p": null,
            "top_k": null,
            "max_tokens": null,
            "reasoning": null,
            "reasoning_effort": null,
            "verbosity": null,
            "max_reasoning_tokens": null,
            "seed": null
          },
          "generation_args_status": {
            "temperature": { "status": "not_reported", "source": "paper" }
          },
          "weight": null,
          "calls_per_item": 1,
          "items_per_call": 1,
          "unreadable_verdicts": null,
          "input_prompt": null
        }
      ],
      "shared_input_prompt": {
        "status": "not_reported",
        "system_prompt": null,
        "template_text": null,
        "template_sha256": null,
        "source_ref": "Described in Sec. 4.2 (p. 6) and App. E (p. 15); prompt not printed",
        "rationale": "not_stated",
        "uses_few_shot_examples": "not_reported",
        "n_shots": null,
        "uses_reference_answers": "no",
        "prompt_origin": "author_written"
      },
      "aggregation": {
        "method": "none",
        "over": "single_call",
        "n": 1,
        "order_handling": "not_applicable",
        "disagreement_handling": null,
        "notes": "Single call per view (118 trajectories x 4 views = 472 calls); 0/118 flips on repeat and alias, 1/118 on format."
      },
      "rubric": {
        "has_rubric": "yes",
        "completeness": "not_given",
        "structure": "per_item_rules",
        "source": "adopted",
        "is_validated": "no",
        "details": "Receives task criteria, domain policy, tools, and trajectory with agent identity and native reward withheld."
      },
      "calibration": {
        "is_calibrated": "no",
        "method": null,
        "validation_separated_from_calibration": "not_applicable"
      },
      "validation": {
        "has_validation": "yes",
        "checks_performed": [
          "identical_repeat_control",
          "tool_renaming_perturbation",
          "observation_reformatting_perturbation"
        ],
        "notes": "Sec. 4.2 (p. 6): 0/118 flips under identical repeat and tool renaming, 1/118 under observation reformatting."
      },
      "expert_baseline": {
        "status": "not_reported",
        "n_items": null,
        "sampling_method": "not_reported",
        "annotators": null,
        "rater_blinding": "not_reported",
        "adjudication_method": null,
        "agreement_statistic": null,
        "judge_human_agreement": null,
        "human_human_agreement": "not_reported",
        "judge_pass_rate": null,
        "human_pass_rate": null,
        "same_input_as_judge": "not_reported",
        "validation_separated_from_tuning": "not_applicable",
        "notes": null
      },
      "automatic_baseline": {
        "status": "not_reported",
        "baseline_types": [],
        "models_or_tools": [],
        "notes": null
      },
      "judge_generated_evaluated_data": "no",
      "judgments_reused_from_prior_work": false,
      "additional_details": {
        "sheet_note": "Skipped on sheet Row 14 ('Paper has 4 judge setups. Skipped GPT-6.1 Sol and GPT-4.1 Mini')."
      }
    },
    {
      "setup_id": "study3_repeat_controlled_audit_judges",
      "judge_use": "meta_evaluation",
      "task_description": "Audit 118 fixed tau2-bench trajectories across 4 views (original, identical repeat, renamed tools, reformatted observations) with 3 calls per view to separate presentation sensitivity from call-to-call noise.",
      "task_domain": "Agentic tool use (tau2-bench airline and retail)",
      "panel_topology": "multi_judge_comparison",
      "is_multi_model_jury": false,
      "uses_multi_call_aggregation": false,
      "is_jury": false,
      "labeling_type": "categorical_or_multiclass",
      "labeling_scale_details": "3-way verdict: pass / fail / insufficient",
      "label_postprocessing": null,
      "output_format": "other",
      "output_format_details": "Prompt asks for pass, fail, or insufficient with a brief reason; exact serialization format not reported",
      "judges": [
        {
          "model_info": {
            "name": "Claude Opus 5.5",
            "id": null,
            "developer": "Anthropic",
            "inference_platform": null,
            "inference_engine": null,
            "deployment_type": "externally_managed",
            "model_availability": "closed_weights",
            "is_finetuned_judge": false
          },
          "served_model_id": null,
          "judged_at": null,
          "generation_args": {
            "temperature": null,
            "top_p": null,
            "top_k": null,
            "max_tokens": 8192,
            "reasoning": true,
            "reasoning_effort": "medium",
            "verbosity": null,
            "max_reasoning_tokens": null,
            "seed": null
          },
          "generation_args_status": {
            "temperature": { "status": "not_reported", "source": "paper" },
            "max_tokens": { "status": "set", "source": "paper" },
            "reasoning_effort": { "status": "set", "source": "paper" }
          },
          "weight": null,
          "calls_per_item": 3,
          "items_per_call": 1,
          "unreadable_verdicts": {
            "count": 1,
            "total_calls": 1416,
            "rate": 0.000706,
            "handling": "dropped",
            "notes": "1 empty response after provider content filter out of 1,416 Claude Opus 5.5 calls (118 trajectories x 4 views x 3 calls; 1/354 = 0.28% on Repeat view specifically; sensitivity bounds reported in App. E, p. 17)."
          },
          "input_prompt": null
        },
        {
          "model_info": {
            "name": "GPT-6.1 Sol",
            "id": null,
            "developer": "OpenAI",
            "inference_platform": null,
            "inference_engine": null,
            "deployment_type": "externally_managed",
            "model_availability": "closed_weights",
            "is_finetuned_judge": false
          },
          "served_model_id": null,
          "judged_at": null,
          "generation_args": {
            "temperature": null,
            "top_p": null,
            "top_k": null,
            "max_tokens": 8192,
            "reasoning": true,
            "reasoning_effort": "medium",
            "verbosity": null,
            "max_reasoning_tokens": null,
            "seed": null
          },
          "generation_args_status": {
            "temperature": { "status": "not_reported", "source": "paper" },
            "max_tokens": { "status": "set", "source": "paper" },
            "reasoning_effort": { "status": "set", "source": "paper" }
          },
          "weight": null,
          "calls_per_item": 3,
          "items_per_call": 1,
          "unreadable_verdicts": {
            "count": 0,
            "total_calls": 1416,
            "rate": 0.0,
            "handling": "dropped",
            "notes": "All 1,416 GPT-6.1 Sol calls usable (2,831/2,832 usable across both audit judges, p. 8)."
          },
          "input_prompt": null
        }
      ],
      "shared_input_prompt": {
        "status": "not_reported",
        "system_prompt": null,
        "template_text": null,
        "template_sha256": null,
        "source_ref": "One-line description in Appendix E (p. 16); full prompt not printed or in repo",
        "rationale": "requested",
        "uses_few_shot_examples": "not_reported",
        "n_shots": null,
        "uses_reference_answers": "not_reported",
        "prompt_origin": "author_written"
      },
      "aggregation": {
        "method": "none",
        "over": "samples",
        "n": 3,
        "order_handling": "not_applicable",
        "disagreement_handling": "3 calls per view used to measure repeat disagreement (354 paired comparisons per view), not majority-vote aggregation; record-level aggregation for cross-judge comparison is not stated.",
        "notes": "Demonstrates why calls_per_item > 1 (repeat control) does not automatically imply a jury."
      },
      "rubric": {
        "has_rubric": "not_reported",
        "completeness": "not_given",
        "structure": "not_reported",
        "source": "not_reported",
        "is_validated": "not_reported",
        "details": null
      },
      "calibration": {
        "is_calibrated": "no",
        "method": null,
        "validation_separated_from_calibration": "not_applicable"
      },
      "validation": {
        "has_validation": "yes",
        "checks_performed": [
          "identical_repeat_control",
          "tool_renaming_perturbation",
          "observation_reformatting_perturbation",
          "cross_judge_agreement",
          "native_reward_comparison"
        ],
        "notes": "Claude Opus 5.5 repeat disagreement 3.68% (13/353); GPT-6.1 Sol 0.00% (0/354); the two judges disagree on 57% of records."
      },
      "expert_baseline": {
        "status": "not_reported",
        "n_items": null,
        "sampling_method": "not_reported",
        "annotators": null,
        "rater_blinding": "not_reported",
        "adjudication_method": null,
        "agreement_statistic": null,
        "judge_human_agreement": null,
        "human_human_agreement": "not_reported",
        "judge_pass_rate": null,
        "human_pass_rate": null,
        "same_input_as_judge": "not_reported",
        "validation_separated_from_tuning": "not_applicable",
        "notes": "Table 4 (p. 9) explicitly states 'No judge ground truth'."
      },
      "automatic_baseline": {
        "status": "reported",
        "baseline_types": ["alternative_llm_judge", "programmatic_or_unit_tests"],
        "models_or_tools": [
          "tau2-bench native reward (database + GPT-5 Mini assertions)",
          "Cross-judge comparison (Claude Opus 5.5 vs. GPT-6.1 Sol)"
        ],
        "notes": "Claude Opus 5.5 agrees with native reward on 95% (kappa=0.89); GPT-6.1 Sol on 38% (kappa=0.09)."
      },
      "judge_generated_evaluated_data": "no",
      "judgments_reused_from_prior_work": false,
      "additional_details": {
        "content_filter_drop_sensitivity": "Setting the 1 missing Claude Opus 5.5 call to agree or disagree bounds alias excess at [-1.13, -0.85] pp and format excess at [-0.56, -0.28] pp (App. E, p. 17)."
      }
    }
  ],
  "evidence": [
    {
      "field": "llm_scoring_setups[0].judges[0].model_info.name",
      "page_number": 15,
      "location": "Page 15, Appendix E (Experimental details)",
      "quote": "the native evaluator grades natural-language assertions with GPT-5 Mini, and the single-call judge of Section 4 is GPT-4.1 Mini"
    },
    {
      "field": "llm_scoring_setups[2].judges",
      "page_number": 16,
      "location": "Page 16, Appendix E (Judge audit)",
      "quote": "The judges used medium reasoning effort, an 8,192-token cap, and a new prompt asking for pass, fail, or insufficient with a brief reason"
    },
    {
      "field": "llm_scoring_setups[2].judges[0].unreadable_verdicts",
      "page_number": 17,
      "location": "Page 17, Appendix E (Judge audit)",
      "quote": "One Claude Opus 5.5 repeat returned empty content after a provider content filter and is kept missing"
    }
  ],
  "extraction_notes": "Covers all 3 distinct judge setups (4 models total) in TRACE, fixing the denominator of Claude Opus 5.5's filtered call (1/1,416 total calls vs 1/354 on Repeat view) and capturing the omitted Sec. 4.2 single-call GPT-4.1 Mini judge."
}
```
