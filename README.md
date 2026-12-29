# Every Jury Ever: Schema v0.2 & Automated LLM-Judge Extraction Pilot

Automated LLM-as-a-Judge metadata extraction benchmark, Pydantic/JSON schema (`v0.2.0-draft`), and `proceedings-to-paper` integration plan built for the **EvalEval Coalition `#every-jury-ever`** working group.

## What Is Included

- **Schema (`schema/judge_schema.py`, `schema/every_jury_ever_v0.2.schema.json`):** Pydantic v2 + JSON Schema aligned with `every_eval_ever` `v0.4.0_dev` (`ModelInfo`, `GenerationArgs`), Issue `#324` (`served_model_id`, `generation_args_status`, `unreadable_verdicts` with denominator invariants), and Issue `#414` / `evalstats` validation fields. Cleanly separates `panel_topology`, `is_multi_model_jury`, and `uses_multi_call_aggregation` so order-swap averaging and repeat controls are not conflated with multi-model juries.
- **Worked Schema Exercises (`examples/draft_doc_json_exercises.md`):** Two schema-validated, PDF-quote-verified mappings for **Row 5 (CodeJudgeBench)** and **Row 14 (TRACE)**.
- **32-Paper Extraction Benchmark (`results/pilot_benchmark_report.md`, `results/benchmark_summary.json`):** Evaluates a leave-one-paper-out majority baseline, a steelmanned full-text regex baseline, and four open-weight models (`qwen4:35b`, `qwen4:35b` + Stage-2 quote verify, `gpt-oss-120b`, `deepseek-v4.1-flash` at `8k` and `16k` output caps, and `glm-5.3-flash`) across all 32 directly downloadable open-access papers (`48` gold setups) from the 47-paper working-group sheet, using paper-clustered Student-$t$ inference (`N = 32` independent papers), 10,000-draw cluster bootstrap, and Holm-Bonferroni FWER control.
- **Integration Note (`docs/eee_integration_plan.md`):** Maps the schema onto `evaleval/every_eval_ever` (`v0.4.0_dev`) and `evaleval/proceedings-to-paper` (`composition/eee.py`) as a quote-free `judge_inventory` step.

## Headline Benchmark Summary (32 Papers, 48 Gold Setups)

| Extractor | Schema Valid | Core 11-Field Acc (Clustered 95% CI) | Judge Models F1 | Setup Detection F1 | Cited-Page Verbatim Quotes | PDF-Verified Temp F1 |
|---|---:|---:|---:|---:|---:|---:|
| Majority LOPO (10 cat. fields) | 32/32 | 68.1% [62.9%, 73.3%] | N/A | N/A | N/A | N/A |
| Steelmanned Regex v2 | 32/32 | 73.6% [68.6%, 78.5%] | 0.480 | 0.823 | 100.0% | 0.583 |
| `qwen4:35b` | 32/32 | 81.1% [75.4%, 86.8%] | 0.875 | 0.834 | 82.0% | 0.968 |
| `qwen4:35b` + Stage-2 Verify | 32/32 | 81.4% [75.7%, 87.0%] | 0.875 | 0.834 | 97.7% | 0.968 |
| `gpt-oss-120b` | 32/32 | 82.0% [77.6%, 86.3%] | 0.820 | 0.827 | 35.2% | 0.839 |
| `deepseek-v4.1-flash` (`8k`) | 29/32 | 76.3% [65.5%, 87.1%] | 0.800 | 0.639 | 88.8% | 0.857 |
| `deepseek-v4.1-flash` (`16k`) | 32/32 | 84.7% [79.3%, 90.1%] | 0.893 | 0.688 | 88.9% | 0.968 |
| `glm-5.3-flash` (`16k`) | 32/32 | 84.7% [79.8%, 89.5%] | **0.951** | 0.636 | 91.2% | **1.000** |

Key takeaways:
- **LLMs tie on overall field accuracy once clustered by paper** (`81.1%` to `84.7%`, all pairwise `p_Holm >= 0.73`), while beating steelmanned regex on `judge_models`, `uses_rubric`, `labeling_type`, `rationale`, and judge temperature (`glm-5.3-flash` hit `1.000` temperature F1 [`16/16` recall, `0` false positives], `0.951` `judge_models` F1, and `100%` setup recall; `deepseek` and `qwen4` hit `0.968` temp F1, all recovering `5/5` PDF-printed temperatures omitted from the sheet).
- **Quote grounding separates models that tie on accuracy:** `gpt-oss-120b` reaches `82.0%` field accuracy with only `35.2%` verbatim cited-page grounding, whereas `glm-5.3-flash` reaches `91.2%` single-pass (with `0` wrong-page citations) and a local Stage-2 quote-verification pass on `qwen4:35b` raises cited-page grounding from `82.0%` to `97.7%` (`p_Holm = 0.011`).
- **Symmetric 3-way error breakdown (`deepseek-v4.1-flash` `51` disagreements):** `18/51` (`35.3%`) true extractor errors, `25/51` (`49.0%`) gold-sheet/schema ambiguities, and `8/51` (`15.7%`) PDF-vs-code gaps (`22/47` papers in the full sheet rely on code repos for tracked fields).

## Reproducing Locally

1. Install Python dependencies (`pydantic>=2.0`, `openai`) and Poppler (`pdftotext`).
2. Run unit & invariant tests:
   ```bash
   python3 -m unittest discover -s tests -v
   ```
3. To re-run the full benchmark end-to-end, export the `#every-jury-ever` annotation sheet to `data/pilot_annotations.csv`, set `OPENAI_BASE_URL` and `OPENAI_API_KEY` (pointing to any OpenAI-compatible inference endpoint), and run:
   ```bash
   bash run_pilot.sh
   ```

*(Raw paper PDFs and the working group's unfinished annotation spreadsheet are excluded from this public repository; `data/corpus_manifest.json` lists all open-access paper URLs and SHA-256 hashes.)*
