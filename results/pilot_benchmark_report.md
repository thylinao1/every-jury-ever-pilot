# Automated LLM-Judge Metadata Extraction Pilot: EvalEval `#every-jury-ever`

- **Date:** `2026-12-29`
- **Codebase & Schema:** `schema/judge_schema.py` (`v0.2.0-draft`, aligned with `every_eval_ever` `v0.4.0_dev`), `scripts/pilot_extract_and_eval.py`, `scripts/aggregate_benchmark.py`
- **Raw Artifacts:** `results/benchmark_summary.json`, `results/benchmark_per_paper_details.json`, `results/runs/{regex,qwen4_35b,qwen4_35b_verify,gpt-oss-120b,deepseek-v4.1-flash,deepseek-v4.1-flash_16k,glm-5.3-flash}/`
- **Zero Gold Leakage:** All extractors read only frozen non-bibliography paper text (`data/paper_texts_cache.jsonl`, extracted via Poppler `pdftotext` with SHA-256 digests). No cell from `data/pilot_annotations.csv` is passed to any extractor or verifier.
- **Compute Cost:** `$0.00` (open-weight LLM runs executed on free NUS SoCLaaS OpenAI-compatible inference).

---

## 1. Corpus, Experimental Protocol, and Selection-Bias Quantification

We audited the `#every-jury-ever` annotation sheet (`data/pilot_annotations.csv`: **47 unique papers**, **81 non-empty judge rows** across 8 annotators after dropping 3 trailing blank rows under `P47`). To avoid preprint-vs-camera-ready version mismatches, we benchmarked on **all 32 directly downloadable gold-URL open-access papers** (`18` ACL Anthology, `12` arXiv, `1` ICLR, `1` PMLR), covering **48 annotated judge setups** (**12 multi-setup papers**, **20 single-setup papers**). The remaining 15 papers (`14` bot-walled OpenReview PDFs and `1` HTTP 503 Nature PDF) are logged in `data/corpus_manifest.json`.

### Corpus Selection Bias: Included 32 vs. Excluded 15 Papers
The directly downloadable 32-paper subset is systematically less complex than the 15 excluded OpenReview/Nature papers (exact two-sided Fisher tests):

| Corpus Slice | Papers | Judge Setups (Setups/Paper) | Multi-Setup Papers | `meta_eval` / `application` / `both` | Code-Sourced (7 Tracked Cols / Any Col) |
|---|---:|---:|---:|---:|---:|
| **All Gold Sheet Papers** | 47 | 81 (1.72) | 24/47 (51.1%) | 28 / 12 / 6 *(1 missing)* | 22/47 (46.8%) / 24/47 (51.1%) |
| **Included (Direct Gold URLs)** | 32 | 48 (1.50) | 12/32 (37.5%) | 15 / 12 / 4 *(1 missing)* | 13/32 (40.6%) / 15/32 (46.9%) |
| **Excluded (OpenReview + Nature)** | 15 | 33 (2.20) | 12/15 (80.0%) | 13 / 0 / 2 | 9/15 (60.0%) / 9/15 (60.0%) |
| **Fisher Exact `p` (Inc. vs. Exc.)** | N/A | N/A | `p = 0.0114` | `meta p = 0.0119`; `app p = 0.0048` | `p = 0.347` |

- **Post-stratification bound:** Reweighting the 32 included papers to match the full 47-paper `(paper_type, multi_setup)` strata shifts LLM macro paper accuracy by `-0.5` to `-1.2 pp` (`deepseek-v4.1-flash 16k`: `84.6% -> 83.9%`; `glm-5.3-flash`: `84.6% -> 83.4%`; `gpt-oss-120b`: `82.0% -> 80.8%`; `qwen4:35b+verify`: `81.2% -> 80.7%`).
- **Expansion note:** Seven of the 14 excluded OpenReview papers (`P27, P28, P29, P32, P33, P34, P35`) note annotator-verified arXiv camera-ready versions in CSV `Notes` and can be incorporated once arXiv/OpenReview cross-linking is added to `build_corpus_cache.py`.

### Protocol Choices (Aligned with `proceedings-to-paper` and `evalstats` `arXiv:2609.35815`)
- **Full non-bibliography page coverage:** Bibliography pages are stripped while preserving all appendices after References (`0/32` papers truncated across all 7 runs at `180k–250k` char caps).
- **Paper-clustered statistical inference (`N = 32` independent papers, `float64`):** Pooling `11` fields across `32` papers (`333` cells) as iid trials understates variance because errors on the same paper are correlated (measured variance design effect **`DEFF = 1.45x–1.79x`** on `glm-5.3-flash` / `qwen4` / `deepseek 16k` and **`5.15x`** on `deepseek 8k`). Primary headline uncertainty uses the paper-clustered ratio estimator (`p_hat = sum(k_i)/sum(n_i)`) with exact Student-$t$ (`df = 31`) 95% CIs and 10,000-draw paper-cluster bootstrap CIs. Paired model comparisons use paper-level paired $t$-tests, 20,000-draw sign-flip permutation tests, and **Holm-Bonferroni / Holm-Šidák FWER adjustments** (within comparison family and across all 17 primary pairs). Individual per-field rows (`<= 1` cell/paper) use exact Wilson 95% CIs, Gwet's AC1, and exact McNemar tests with Holm-Bonferroni FWER across fields.
- **Zero survivorship bias:** Failed extractions (`schema_valid=False`, e.g., `3/32` papers on `deepseek 8k`) are scored `False` strictly on evaluable gold fields, contribute `0.0` to `setup_detection` and `judge_models` P/R/F1, and remain inside `macro_f1`, `cohens_kappa`, `gwets_ac1`, and stratified buckets. Multi-setup evaluation reports both matched-setup accuracy and `all_gold_setups_accuracy` (penalizing unmatched gold rows).
- **Post-normalization schema validity & telemetry:** The earlier 160 LLM checkpoints were collected before per-rule rescue counters were added to `_post_fix_common_schema_slips()`; `glm-5.3-flash` logs full `schema_rescue_counts` across all `32/32` papers (`7` `topology_jury_synced` fixes, `0` other rescues). `schema_valid` below reflects post-normalization schema validity alongside exact `attempt-1` pass rates (`32/32` for `deepseek 16k`; `29/32` for `glm-5.3-flash`; `27/32` for `qwen4:35b` and `gpt-oss-120b`).

---

## 2. Main Multi-Model Benchmark Results (32 Papers, 48 Gold Setups)

| Extractor | Schema Valid (Att. 1) | Core 11-Field Ratio Acc (Paper-Clustered `t` 95% CI; DEFF) | Paper Median / Min | Judge Models P / R / F1 | Setup Detection P / R / F1 | Cited-Page / In-Doc Verbatim Quotes | Temp. F1 (TP/16, FP) | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Majority LOPO** (10 cat. fields) | 32/32 | 68.1% [62.9%, 73.3%] (205/301; 0.91x) | 70.0% / 33.3% | N/A | N/A | N/A | N/A | 0.0s |
| **Steelmanned Regex v2** | 32/32 (32/32) | 73.6% [68.6%, 78.5%] (245/333; 1.01x) | 72.7% / 40.0% | 0.53 / 0.62 / 0.480 | 0.97 / 0.76 / 0.823 | 100.0% / 100.0% (92/92) | 0.583 (7/16, 1) | 0.03s |
| **`qwen4:35b`** (35B MoE, 1M ctx) | 32/32 (27/32) | 81.1% [75.4%, 86.8%] (270/333; 1.70x) | 85.4% / 45.5% | 0.89 / 0.92 / 0.875 | **0.80 / 0.96 / 0.834** | 82.0% / 90.1% (141/172) | **0.968** (15/16, 0) | **32.1s** |
| **`qwen4:35b` + Stage-2 Verify** | 32/32 (27/32) | 81.4% [75.7%, 87.0%] (271/333; 1.69x) | 85.4% / 45.5% | 0.89 / 0.92 / 0.875 | **0.80 / 0.96 / 0.834** | **97.7% / 97.7%** (167/171) | **0.968** (15/16, 0) | 56.5s |
| **`gpt-oss-120b`** (120B, `low`) | 32/32 (27/32) | 82.0% [77.6%, 86.3%] (273/333; 1.02x) | 81.8% / 50.0% | 0.91 / 0.81 / 0.820 | 0.83 / 0.92 / 0.827 | 35.2% / 51.8% (57/162) | 0.839 (13/16, 2) | 92.0s |
| **`deepseek-v4.1-flash`** (8k cap) | 29/32 (29/32) | 76.3% [65.5%, 87.1%] (254/333; 5.15x) | 84.7% / 0.0% | 0.82 / 0.83 / 0.800 | 0.54 / 0.90 / 0.639 | 88.8% / 88.8% (158/178) | 0.857 (12/16, 0) | 57.1s |
| **`deepseek-v4.1-flash` (`16k`)** | **32/32 (32/32)** | **84.7% [79.3%, 90.1%]** (282/333; 1.79x) | **89.4%** / 40.0% | 0.91 / 0.93 / 0.893 | 0.57 / 0.99 / 0.688 | 88.9% / 88.9% (176/198) | 0.968 (15/16, 0) | 50.8s |
| **`glm-5.3-flash` (`16k`)** | **32/32 (29/32)** | **84.7% [79.8%, 89.5%]** (282/333; 1.45x) | 81.8% / **50.0%** | **0.95 / 0.98 / 0.951** | 0.50 / **1.00** / 0.636 | 91.2% / 91.2% (186/204) | **1.000** (16/16, 0) | 40.9s |

### Paper-Clustered Paired Inference (`N = 32` Papers, Holm-Bonferroni FWER)
- **LLMs vs. Baselines (family of 7 pairs):**
  - `glm-5.3-flash` vs. Majority LOPO: `+15.3 pp`, cluster bootstrap `[+10.7, +19.7]`, paper W/T/L `24/6/2`, `p_t = 3.50e-7`, `p_perm = 5.00e-5`, **`p_HolmFam = 2.45e-6`** (`p_HolmAll = 5.96e-6`).
  - `deepseek-v4.1-flash (16k)` vs. Majority LOPO: `+16.0 pp`, cluster bootstrap `[+9.8, +21.7]`, paper W/T/L `24/6/2`, `p_t = 1.07e-5`, `p_perm = 1.00e-4`, **`p_HolmFam = 6.44e-5`** (`p_HolmAll = 1.72e-4`).
  - `deepseek-v4.1-flash (16k)` vs. Steelmanned Regex v2: `+11.1 pp`, bootstrap `[+5.7, +16.6]`, W/T/L `21/5/6`, `p_t = 4.81e-4`, `p_perm = 7.50e-4`, **`p_HolmFam = 0.0024`** (`p_HolmAll = 0.0072`).
  - `glm-5.3-flash` vs. Steelmanned Regex v2: `+11.1 pp`, bootstrap `[+5.2, +17.2]`, W/T/L `18/10/4`, `p_t = 0.0012`, `p_perm = 0.0013`, **`p_HolmFam = 0.0046`** (`p_HolmAll = 0.0162`).
  - `gpt-oss-120b` vs. Steelmanned Regex v2: `+8.4 pp`, bootstrap `[+3.7, +13.0]`, W/T/L `20/6/6`, `p_t = 0.0020`, `p_perm = 0.0019`, **`p_HolmFam = 0.0059`** (`p_HolmAll = 0.0254`).
  - `qwen4:35b+verify` vs. Steelmanned Regex v2: `+7.8 pp`, bootstrap `[+0.3, +14.9]`, W/T/L `17/9/6`, nominal `p_t = 0.0471` / `p_perm = 0.0461`, **`p_HolmFam = 0.0942`** (borderline after family-wise correction due to `qwen4`'s `1.69x` paper-level variance).
- **LLM vs. LLM Head-to-Head Field Accuracy (family of 8 pairs, no significant difference):**
  - `glm-5.3-flash` vs. `deepseek-v4.1-flash (16k)`: `+0.0 pp`, bootstrap `[-2.8, +3.3]`, W/T/L `6/17/9`, `p_t = 0.982`, **`p_HolmFam = 1.00`**.
  - `glm-5.3-flash` vs. `qwen4:35b`: `+3.6 pp`, bootstrap `[+0.0, +8.2]`, W/T/L `11/16/5`, `p_t = 0.091`, **`p_HolmFam = 0.727`**.
  - `glm-5.3-flash` vs. `qwen4:35b+verify`: `+3.3 pp`, bootstrap `[-0.3, +8.0]`, W/T/L `10/17/5`, `p_t = 0.120`, **`p_HolmFam = 0.837`**.
  - `deepseek-v4.1-flash (16k)` vs. `qwen4:35b`: `+3.6 pp`, bootstrap `[-0.3, +8.5]`, W/T/L `12/14/6`, `p_t = 0.120`, `p_perm = 0.118`, **`p_HolmFam = 0.837`** *(naive iid cell-level McNemar gave a spurious `p = 0.0357`, illustrating why clustering by paper is required)*.
  - `glm-5.3-flash` vs. `gpt-oss-120b`: `+2.7 pp`, bootstrap `[-1.8, +7.4]`, W/T/L `10/13/9`, `p_t = 0.297`, **`p_HolmFam = 1.00`**.
  - `deepseek-v4.1-flash (16k)` vs. `gpt-oss-120b`: `+2.7 pp`, bootstrap `[-2.1, +7.8]`, `p_t = 0.336`, **`p_HolmFam = 1.00`**.
- **Paper-Clustered Cited-Page Quote Grounding (family of 9 pairs, clear statistical separation):**
  - `qwen4:35b+verify` (`97.7%`, `29/32` papers at `100%`) vs. `qwen4:35b` (`82.0%`, `17/32` at `100%`): **`+15.7 pp`**, bootstrap `[+7.6, +25.4]`, W/T/L `13/19/0`, `p_t = 0.0028`, **`p_Holm = 0.0112`**.
  - `qwen4:35b+verify` (`97.7%`) vs. `deepseek-v4.1-flash (16k)` (`88.9%`): **`+8.8 pp`**, bootstrap `[+4.3, +13.5]`, W/T/L `12/19/1`, `p_t = 0.0014`, **`p_Holm = 0.0069`**.
  - `qwen4:35b+verify` (`97.7%`) vs. `glm-5.3-flash` (`91.2%`, `20/32` at `100%`): **`+6.5 pp`**, bootstrap `[+2.4, +11.2]`, W/T/L `11/19/2`, `p_t = 0.0111`, **`p_Holm = 0.0333`**.
  - `glm-5.3-flash` (`91.2%`) vs. `gpt-oss-120b` (`35.2%`, `N = 31` papers with spans): **`+55.7 pp`**, W/T/L `28/1/2`, `p_t = 1.28e-10`, **`p_Holm = 1.02e-9`**.
  - `deepseek-v4.1-flash (16k)` (`88.9%`) vs. `gpt-oss-120b` (`35.2%`): **`+53.4 pp`**, W/T/L `27/2/2`, `p_t = 7.02e-9`, **`p_Holm = 4.91e-8`**.
- **8k vs. 16k Output-Token Cap Ablation (`deepseek-v4.1-flash`):** Raising `max_tokens` from `8,192` to `16,384` repaired all `3/3` truncated papers (`P7, P21, P25`), raising ratio accuracy by `+8.4 pp` (`76.3% -> 84.7%`) and setup F1 from `0.639` to `0.688`. Because all 33 failed cells came from `3` papers (`W/T/L = 3/29/0`, `DEFF = 5.15x`), paper-clustered inference gives `p_t = 0.0885` and exact sign-flip `p_perm = 0.250` (minimum possible two-sided sign-flip `p` with 3 non-zero clusters), whereas naive cell-level McNemar gave `7.45e-9`.

### Operational Takeaways & Sensitivity Checks
1. **Quote grounding and judge-model precision separate models that tie on overall accuracy:** All four 32/32-valid LLMs are statistically tied on overall 11-field accuracy (`81.1%–84.7%`, `p_Holm >= 0.73`), yet `glm-5.3-flash` leads single-pass models on `judge_models` F1 (`0.951`, `96.9%` pass rate), judge temperature (`1.000` F1, `16/16` recall, `0` FPs), setup recall (`1.00`), and cited-page verbatim quotes (`91.2%`, `0` wrong-page citations), whereas `gpt-oss-120b` fails verbatim cited-page grounding on `64.8%` of spans (`78` paraphrased/ellipsis-stitched quotes not in doc, `27` wrong-page citations, `0` spans on `P46`). Stage-2 local quote verification on `qwen4:35b` raises cited-page grounding to `97.7%` (`p_Holm = 0.0112`) with zero loss in field accuracy.
2. **Primary-fallback sensitivity (`evaluate_paper_full`):** When fewer setups are emitted than gold rows and `gold_rows[0]` is unmatched in 1-to-1 matching, scoring `gold_rows[0]` strictly as `False` leaves both `deepseek-v4.1-flash (16k)` and `glm-5.3-flash` unchanged at **`84.7%`** (`0` fallbacks), while shifting `gpt-oss-120b` (`82.0% -> 77.8%`, `2` fallbacks: `P11, P45`), `qwen4:35b+verify` (`81.4% -> 76.6%`, `2` fallbacks: `P11, P21`), and `regex` (`73.6% -> 67.0%`, `3` fallbacks: `P21, P22, P45`).
3. **Setup-granularity vs. hallucination & threshold stability:** Across bipartite matching thresholds `w in {1.0, 1.5, 2.0, 2.5}`, LLM setup F1 is invariant (`qwen4+verify`: `0.834`; `glm-5.3-flash`: `0.636` with `1.00` recall across all four thresholds; `deepseek 16k`: `0.698 / 0.688 / 0.688 / 0.688`). Manual audit of extra predicted setups on `deepseek 16k` and `glm-5.3-flash` confirms they are overwhelmingly real secondary/ablation setups in the papers that human annotators explicitly marked *"Skipped"* in CSV `Notes` (`P12, P13, P14, P15, P23, P24, P25, P26, P37, P38`).
4. **PDF-vs-code evaluation sensitivity:** Scoring against all gold cells including code-only values lowers `deepseek-v4.1-flash (16k)` `rationale` accuracy from `80.0%` to `75.0%` (`-5.0 pp`) and `judge_models` F1 from `0.893` to `0.873` (`-0.020`), and shifts `glm-5.3-flash` `rationale` from `76.0%` to `67.9%` (`-8.1 pp`) and `judge_models` F1 from `0.951` to `0.930` (`-0.021`).

---

## 3. Field-by-Field Breakdown: Answering Jan Batzner's Nov 12 Question

*"Which judge fields are regex-extractable, which need an LLM, and which still require human review or code inspection?"*

| Field (Primary Paper-Level) | N | Majority LOPO | Steelmanned Regex v2 | `qwen4:35b+verify` | `gpt-oss-120b` | `deepseek-v4.1-flash (16k)` | `glm-5.3-flash` (Wilson 95% CI; AC1) | Automation Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `is_jury_strict` (Dec 9 ≥2 models) | 31 | 83.9% | 96.8% | **100.0%** | **100.0%** | 96.8% | **100.0%** [89.0%, 100.0%] (1.00) | **Auto-ready** (LLM 97–100%; regex 96.8%) |
| `judge_models` (F1 ≥ 0.5 / mean F1) | 32 | N/A | 68.8% (F1 0.48) | 90.6% (F1 0.88) | 84.4% (F1 0.82) | 90.6% (F1 0.89) | **96.9%** [84.3%, 99.5%] (F1 **0.95**) | **Needs LLM** (+0.47 F1; regex mixes evaluated LLMs) |
| `uses_rubric` | 31 | 87.1% | 64.5% | 83.9% | 87.1% | **93.5%** | **93.5%** [79.3%, 98.2%] (0.92) | **Needs LLM** (+29.0 pp over regex) |
| `is_jury_broad` (incl. repeats) | 31 | 64.5% | 74.2% | 90.3% | 87.1% | **93.5%** | 90.3% [75.1%, 96.7%] (0.82) | **Needs LLM + schema split** (+16–19 pp over regex) |
| `labeling_type` | 32 | 46.9% | 68.8% | **87.5%** | 81.2% | **87.5%** | **87.5%** [71.9%, 95.0%] (0.85) | **Needs LLM** (+18.8 pp over regex) |
| `has_validation` | 30 | 86.7% | 80.0% | **86.7%** | **86.7%** | **86.7%** | **86.7%** [70.3%, 94.7%] (0.85) | **High prevalence skew** (majority = 86.7%) |
| `has_human_baseline` | 31 | 58.1% | 67.7% | 80.7% | **87.1%** | 83.9% | 83.9% [67.4%, 92.9%] (0.69) | **Needs LLM** (+16–19 pp over regex) |
| `uses_examples` (few-shot) | 28 | 85.7% | 82.1% | 82.1% | 82.1% | 82.1% | 82.1% [64.4%, 92.1%] (0.78) | **Prompt-absent abstention trap** (see §5) |
| `paper_type` (strict 3-way) | 31 | 48.4% | 71.0% | 71.0% | 64.5% | 77.4% | **80.6%** [63.7%, 90.8%] (0.72) | **Needs rubric for `both` vs. `application`** |
| `rationale` (PDF-verifiable) | 25 | 56.0% | 56.0% | 76.0% | 68.0% | **80.0%** | 76.0% [56.6%, 88.5%] (0.70) | **Needs LLM + code repo** (+20–24 pp over regex) |
| `uses_reference_answers` | 31 | 71.0% | 83.9% | 71.0% | **87.1%** | 77.4% | 74.2% [56.8%, 86.3%] (0.66) | **LLM + review** (`gpt-oss` 87.1%, regex 83.9%) |
| `has_automatic_baseline` | 31 | 58.1% | 67.7% | 64.5% | 71.0% | **74.2%** | 67.7% [50.1%, 81.4%] (0.39) | **Hardest field (needs human review)** |

---

## 4. Reproducible 32-Paper PDF-Verified Temperature Audit

Every one of the 32 PDFs was verified directly against raw PDF text and hyperparameter tables (`aggregate_benchmark.py:PDF_VERIFIED_JUDGE_TEMPS`): **16 papers** explicitly state a judge decoding temperature in the PDF (`11` recorded in the gold CSV plus **`5` omitted from the CSV but printed verbatim in PDF tables/text**: `P4` p. 15 Table 5 `0.0`, `P6` p. 7 Table 1 `1.0`, `P7` p. 17 Table 9 `0.0`, `P17` p. 13 Table 7 `0.0`, `P21` p. 3 `0.0`), and **16 papers** do not state a judge temperature in the PDF (`5` code-only papers `P1, P14, P19, P26, P38`, `3` evaluated-model temperature traps `P8, P11, P37`, and `8` unreported papers).

| Extractor | PDF-Stated Recall (Any Setup) | CSV-in-PDF Recall | Sheet Omissions Recovered | Absent Abstention (TN/16) | Code-Only Null | Non-Judge Traps Null | False Positives | Temp. F1 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Steelmanned Regex v2** | 7/16 (43.8%) | 4/11 | 3/5 | 15/16 (93.8%) | 5/5 | 2/3 | `P11` (eval model `0.2`) | 0.583 |
| **`qwen4:35b` / `+verify`** | **15/16 (93.8%)** | 10/11 | **5/5** | **16/16 (100.0%)** | **5/5** | **3/3** | None *(missed `P25`)* | **0.968** |
| **`gpt-oss-120b`** | 13/16 (81.2%) | 9/11 | 4/5 | 14/16 (87.5%) | 4/5 | 2/3 | `P11`, `P38` (eval models) | 0.839 |
| **`deepseek-v4.1-flash (16k)`** | 15/16 (93.8%) | 10/11 | **5/5** | **16/16 (100.0%)** | **5/5** | **3/3** | None *(missed `P39`)* | 0.968 |
| **`glm-5.3-flash`** | **16/16 (100.0%)** | **11/11** | **5/5** | **16/16 (100.0%)** | **5/5** | **3/3** | **None (0 FN, 0 FP)** | **1.000** |

`glm-5.3-flash` achieved **`1.000` temperature F1 (`16/16` recall, `16/16` absent abstention, `0` false positives)** across all 32 papers, while `deepseek-v4.1-flash (16k)` and `qwen4:35b` both reached `0.968` (`15/16`, `0` false positives) — all three correctly rejected evaluated-model and simulated-user temperature traps on `P8, P11, P14, P26, P37, P38` and recovered all `5/5` PDF-printed temperatures missed by the gold sheet. On `P10` (`1.2`), all three placed the pairwise judge temperature in a secondary setup rather than setup #0.

---

## 5. Symmetric 3-Way Error Taxonomy (All Models, Deterministic & Persisted)

Applying identical, model-agnostic, PDF-verified taxonomy rules across all models (`aggregate_benchmark.py:_classify_mismatch_3way_symmetric`) partitions all primary-setup 11-core disagreements cleanly:

| Extractor | Total Disagreements | 1. True Extractor Error | 2. Gold/Schema Ambiguity | 3. PDF-vs-Code / External Gap | Unambiguous PDF-Verifiable Acc |
|---|---:|---:|---:|---:|---:|
| **Steelmanned Regex v2** | 88 | 64 (72.7%) | 21 (23.9%) | 3 (3.4%) | 245/309 (79.3%) |
| **`gpt-oss-120b`** | 60 | 35 (58.3%) | 22 (36.7%) | 3 (5.0%) | 273/308 (88.6%) |
| **`qwen4:35b+verify`** | 62 | 27 (43.5%) | 28 (45.2%) | 7 (11.3%) | 271/298 (90.9%) |
| **`glm-5.3-flash`** | 51 | 24 (47.1%) | 20 (39.2%) | 7 (13.7%) | 282/306 (92.2%) |
| **`deepseek-v4.1-flash (16k)`** | 51 | **18 (35.3%)** | 25 (49.0%) | 8 (15.7%) | **282/300 (94.0%)** |

- **Category 1 (`18/51` on `deepseek 16k`):** Over-predicting `has_automatic_baseline=yes` (`P6, P7, P16, P17, P19`) and `has_validation=yes` (`P14, P17, P19`); missing `is_jury_strict=yes` on `P24` (BCH aggregator); calling `0–3` ordinal scales `categorical_or_multiclass` (`P9, P43`); prioritizing App. B.1 `Llama-3-8B` over main `Qwen2.5-VL` (`P39`); misclassifying `paper_type` (`P15, P23, P39`) and `uses_reference_answers` (`P23, P39`); `P3` `uses_rubric`.
- **Category 2 (`25/51` on `deepseek 16k`):** Verified raw-PDF gold-sheet contradictions on **`P7`** (App. D uses pairwise formats with rationale and MT-Bench/AlpacaFarm human preferences, contradicting `Binary` / `single token` / `Has human baseline = N`), **`P20`** (p. 1 introduces 11,100 human-annotated FS-HAJailBench labels and compares against SLM/GPT-4o judge baselines, contradicting `Has human baseline = N` and `Has automatic baseline = N`), and **`P21`** (p. 3 evaluates against human essay and SummEval ratings, contradicting `Has human baseline = N`); meta-eval single-row model subsetting on `P3` & `P5` (sheet lists 1 of 5/26 judges while extractors recalled the full panel); pairwise logits coded `probability` on `P16`; speculative `"likely ... unknown"` rationale on `P17`; `N*`/rubric/absent-prompt boundaries (`P6, P8, P9, P11, P12, P19, P22, P38, P43, P46, P47`).
- **Category 3 (`8/51` on `deepseek 16k`):** Prompt-internal fields absent from the PDF that live only in external papers (`P9` UMBRELA) or GitHub repos (`P14` `tau2-bench`, `P20` `multi_agent_judge_default_prompt_cache.py`), where `deepseek` faithfully abstained (`not_reported`/`not_stated`).

---

## 6. Stratified Performance & Annotator-Coding Heterogeneity

- **By Paper Type:** `deepseek-v4.1-flash 16k` (`both` `92.5%`, `application` `87.4%`, `meta_eval` `80.8%`); `glm-5.3-flash` (`both` `95.0%` [38/40], `application` `84.3%` [107/127], `meta_eval` `82.7%` [129/156]).
- **By Jury Topology:** `deepseek-v4.1-flash 16k` (`same_model_multi_call` `95.8%`, `multi_model_jury` `87.0%`, `single_call_judge` `80.2%`); `glm-5.3-flash` (`same_model_multi_call` `94.4%`, `multi_model_jury` `85.2%`, `single_call_judge` `81.2%`).
- **Annotator-Coding Heterogeneity (major confounder of apparent `meta_eval` difficulty):** Across all four LLMs, agreement on the 7 papers annotated by one annotator (`P6, P7, P16, P17, P20, P21, P22`, which contain the sheet contradictions and sparse cells above) is substantially lower than across the other 7 annotators combined:
  - `deepseek-v4.1-flash (16k)`: `70.4%` (`50/71`) vs. **`88.5%`** (`232/262`), gap **`-18.1 pp`**.
  - `glm-5.3-flash`: `71.8%` (`51/71`) vs. **`88.2%`** (`231/262`), gap **`-16.3 pp`**.
  - `qwen4:35b+verify`: `73.2%` (`52/71`) vs. **`83.6%`** (`219/262`), gap **`-10.3 pp`**.
  - `gpt-oss-120b`: `77.5%` (`55/71`) vs. **`83.2%`** (`218/262`), gap **`-5.7 pp`**.

---

## 7. Recommendations for the Mid-January `#every-jury-ever` Sync

1. **Use hybrid automated extraction + deterministic quote verification (`ere inventory-judges`):** Open-weight LLMs on university GPUs (`$0` API fees) reach `81.1%–84.7%` unadjusted accuracy (`90.9%–94.0%` on unambiguous PDF-verifiable cells), `0.951` `judge_models` F1, and `1.000` temperature F1 (`glm-5.3-flash`), outperforming steelmanned regex by `+8.4` to `+11.1 pp` (`p_HolmFam <= 0.0059` for `deepseek 16k`, `glm-5.3-flash`, and `gpt-oss-120b`). Pair extraction with a deterministic local quote-verification gate (and Stage-2 repair, raising cited-page verbatim grounding to `97.7%`) and route `has_automatic_baseline`, `paper_type`, and omitted-prompt cells to Extraction Review Cards.
2. **Adopt `v0.2.0` schema alignment with `every_eval_ever` `v0.4.0_dev`:** Reuse EEE `ModelInfo` and `GenerationArgs` (mapping `seed` and optional `id` cleanly per `docs/eee_integration_plan.md`), attach `served_model_id` / `judged_at` / `generation_args_status` / `unreadable_verdicts` (with denominator validators) on `JudgeConfig`, separate `is_multi_model_jury` from `uses_multi_call_aggregation`, and keep `not_reported` distinct from `no`.
3. **Add lightweight GitHub config/prompt inspection & dual-annotator reconciliation:** Because `46.8%` (`22/47`) of annotated papers depend on code repos on tracked fields (`51.1%` / `24/47` across all columns) and inter-annotator coding conventions explain up to `18.1 pp` of apparent error, pairing PDF extraction with targeted `--code-repo` inspection and explicit boundary guidelines for `has_human_baseline`, `has_automatic_baseline`, and `both` will yield the largest accuracy gain.
