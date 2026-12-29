# Upstream Integration Plan: `#every-jury-ever` into `every_eval_ever` (`v0.4.0_dev`) & `proceedings-to-paper`

> Grounded directly in upstream `evaleval/every_eval_ever` (`v0.4.0_dev` & `main` `v0.3.0`, Issues `#324` & `#414`) and `evaleval/proceedings-to-paper` (`main`, inspected 2026-12-29). Designed for **zero breaking changes** to both repos.

---

## 1. Plugging `#every-jury-ever` into `every_eval_ever` (`v0.4.0_dev`)

### Current Upstream State
- In `main` (`v0.3.0`), `evaluation_results[].metric_config.llm_scoring` existed as a minimal block (`judges: list[JudgeConfig]`, required `input_prompt`, 4-value `aggregation_method`, scalar `expert_baseline`).
- In `v0.4.0_dev` (PR `#308`), `llm_scoring` was removed from `eval.schema.json` to keep the core EEE schema lean while `#every-jury-ever` designs a modular judge extension (confirmed by `@gbemike` in Issue `#324`).
- `v0.4.0_dev` already standardizes `ModelInfo` (`name`, `id`, `developer`, `inference_platform`, `inference_engine`, `additional_details.{deployment_type, model_availability}`) and `GenerationArgs` (`temperature`, `top_p`, `top_k`, `max_tokens`, `reasoning`, `reasoning_effort`, `verbosity`, `max_reasoning_tokens`, `prompt_template`, `sandbox`).

### Proposed Non-Breaking Modular Extension
1. **New companion schema file:** `every_eval_ever/schemas/llm_judge_extension.schema.json` (generated from `schema/judge_schema.py` `v0.2.0`), reusing upstream `every_eval_ever/eval_types.py` types (`ModelInfo`, `InferenceEngine`, `GenerationArgs`) with three explicit strict-compatibility mappings verified against `v0.4.0_dev`:
   - Upstream `GenerationArgs` uses `ConfigDict(extra="forbid")` and omits `seed`; when embedding inside EEE `v0.4.0_dev`, either propose `seed: int | None = None` on upstream `GenerationArgs` or keep `seed` on `JudgeConfig`.
   - Upstream `ModelInfo` requires `id: str` and places `deployment_type` / `model_availability` inside `additional_details`; paper-extracted records where snapshot/HF IDs are unreported use `id: str | None` in the standalone extraction schema and map to `"unknown/<normalized_name>"` (plus `additional_details["id_reported"] = "false"`) during EEE composition, while placing `is_finetuned_judge` on `JudgeConfig` or `ModelInfo.additional_details`.
   - Converters (Inspect AI, HELM, MT-Bench, AlpacaEval, HLE, LEXam) pass identical model/generation objects without renaming keys.
2. **Optional hook on `MetricConfig` (or sidecar link):**
   - Option A (inline typed extension, preferred by Issue `#324`): optional `metric_config.llm_scoring: LlmScoringSetup | None` referencing `llm_judge_extension.schema.json#/$defs/LlmScoringSetup`. Existing non-judge EEE records remain 100% valid unchanged.
   - Option B (companion sidecar, matching `detailed_evaluation_results` and Issue `#414` `CLR v0`): `evaluation_results[].metric_config.llm_scoring_ref` pointing to a separate judge-config JSON keyed by `evaluation_result_id` (avoids duplicating large judge templates across 50 metric rows in one file).
   - **Recommended hybrid:** Support inline `llm_scoring` for single-metric / adapter records AND `input_prompt.template_sha256` deduplication + optional sidecar link (`clr_file_path`) for Issue `#414`'s per-item `Calibration Label Record (CLR v0)` human-label JSONL so `evalstats` PPI / Rogan-Gladen intervals can be recomputed directly from raw human labels.
3. **Key v0.2.0 Additions Over v0.3.0 (All Grounded in the 47-Paper Audit & Issues `#324`/`#414`):**
   - On `JudgeConfig` (leaving `ModelInfo` pure EEE): `served_model_id`, `judged_at`, `generation_args`, `generation_args_status` (`set | provider_default | rejected_by_model | not_reported`), `calls_per_item`, `items_per_call`, `unreadable_verdicts` (`count`, `total_calls`, `rate`, `handling` with denominator validator), per-judge `input_prompt` override.
   - On `LlmScoringSetup`: explicit `panel_topology` (`single_judge`, `repeated_sampling_same_model`, `multi_model_jury`, `multi_agent_deliberation`, `multi_judge_comparison`, `chained_or_hierarchical`, `round_robin_panel`), strict `is_multi_model_jury` + `is_jury` invariant (resolving the Dec 9 definition vs sheet-annotator ambiguity), `uses_multi_call_aggregation`, `labeling_type` + `label_postprocessing`, structured `rubric`, `calibration`, `validation`, `expert_baseline` (with `sampling_method`, `rater_blinding`, `adjudication_method`, `validation_separated_from_tuning` per `evalstats` Box 1 & Issue `#414`), `automatic_baseline`, and risk flags (`judge_generated_evaluated_data`, `judgments_reused_from_prior_work`).

---

## 2. Plugging Automated Judge Extraction into `evaleval/proceedings-to-paper`

### Why `dataset_inventory` Is the Exact Architectural Template
In `evaleval/proceedings-to-paper` (`docs/architecture.md`), numeric benchmark extraction runs through a strict 5-stage candidate chain (`block_candidate_extraction -> row_disposition -> tuple_resolution -> independent_verification -> origin_retrieval`), while **`dataset_inventory`** (`ere inventory-datasets`) runs cleanly as a **6th annotation-only boundary beside the chain**:
- Reuses frozen PDF bytes + Poppler `pdftotext` layout + bibliography filtering (`sources/manifest.py`, `extraction/pdf_layout.py`, `extraction/region_index.py`).
- Emits two clean artifacts:
  1. **Quote-free public gate:** `<paper>/judge-inventory.json` (model/setup IDs, normalized fields, quote-free `FieldSourceRef` with `page` + `quote_sha256` + `quote_verified`, prompt/schema/model hashes, latency/token telemetry).
  2. **Private full proposal:** `<paper>/private/judge-inventory.jsonl` (verbatim quotes, raw provider response envelopes — never published in public snapshots).
- Never mutates `observations.jsonl` or invalidates existing `observation_id` / tuple / verifier hashes.

### Concrete Module Extension Points in `src/proceedings_to_eee/`
1. **`src/proceedings_to_eee/resolution/judge_inventory.py`** *(new, parallel to `resolution/dataset_inventory.py`)*:
   - Consumes the frozen non-bibliography layout pages (filtering ONLY bibliography blocks so appendices after References survive, matching `proceedings-to-paper`'s Oct 2026 fix).
   - Calls structured extraction (`EveryJuryEverPaperRecord` / `LlmScoringSetup`) via the existing provider abstraction (`providers/openrouter.py` or a new `providers/openai_compat.py` adapter supporting local vLLM / university SoCLaaS open-weight endpoints with `require_exact_returned_model` & budget ledger tracking).
   - Deterministically verifies every `EvidenceSpan` quote against frozen page text (`exact_whitespace` vs `layout_compact`, populating `quote_sha256` and `quote_verified`), dropping or flagging unverified claims for human review (`Extraction Review Cards`) rather than self-certifying LLM output.
2. **`src/proceedings_to_eee/composition/eee.py`** *(small, additive hook near lines 192–195 and 571/616)*:
   - Currently lines 192–195 already extract `ActorRole.EVALUATION_INSTRUMENT` names into `metric_config.additional_details["evaluation_instrument"]`, while lines 128, 571, and 616 propagate `dataset_inventory_sha256` into `source_metadata.additional_details`.
   - When a verified `judge-inventory.json` exists for the paper, bind `evaluation_instrument` deterministically to the matching `LlmScoringSetup` (exact/alias match, recording `judge_binding_class` and `judge_inventory_sha256` in `source_metadata.additional_details`, mirroring `dataset_inventory_sha256`).
3. **`src/proceedings_to_eee/cli.py`** *(new subcommand)*:
   - Add `ere inventory-judges` (mirrors `ere inventory-datasets`), plus optional `--code-repo` inspection hook for papers whose `Code` link exists in the manifest (directly addressing the **46.8% [22/47] tracked-field / 51.1% [24/47] any-column PDF-vs-Code reporting gap** uncovered in our 47-paper audit: `temperature`, `max_tokens`, `served_model_id`, and `output_format` frequently live only in GitHub config/prompt files, never in the PDF).
4. **`src/proceedings_to_eee/reporting/extraction_review_cards.py`**:
   - Surface per-field provenance status (`verified_on_cited_page` / `code_only_missing_from_pdf` / `unverified_needs_review`) on Extraction Review Cards so `#every-jury-ever` human annotators shift from annotating from scratch to **fast verification of flagged fields** (directly fulfilling the Nov 12 sync goal).

---

## 3. Open-Weight Compute Scaling Path (Zero API Cost)
- Our pilot demonstrates that open-weight models (`glm-5.3-flash`, `deepseek-v4.1-flash`, `qwen4:35b`, `gpt-oss-120b`) served via standard OpenAI-compatible vLLM / SoCLaaS endpoints handle full non-bibliography papers (up to 200k chars / ~50k tokens) with near-100% strict Pydantic v2 JSON validity and zero per-token API fees.
- Adding a thin `providers/openai_compat.py` client alongside `providers/openrouter.py` lets EvalEval run 500–3,000+ proceedings papers (ACL Anthology, NeurIPS, ICML, ICLR) on university GPU clusters (e.g. NUS SoC A100/H100/H200 via vLLM or SoCLaaS) while preserving identical checkpoint contracts, quote verification, and `RUN-SEAL.json` provenance guarantees.
