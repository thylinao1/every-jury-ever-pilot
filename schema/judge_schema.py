"""Formal Pydantic v2 + JSON Schema v0.2.0-draft for EvalEval #every-jury-ever.

Aligned directly with:
- Upstream Every Eval Ever v0.4.0_dev (`ModelInfo`, `InferenceEngine`, `GenerationArgs`)
- EEE Issue #324 (`served_model_id`, `judged_at`, `generation_args_status`, `input_prompt_sha256`)
- EEE Issue #414 & `evalstats` (arXiv:2609.35815) (`sampling_method`, `rater_blinding`,
  `validation_separated_from_tuning`, `calibration`)
- `LLJ Cards` (arXiv:2609.24516) (functionality/use, prompt/rubric operationalization, post-processing)
- `evaleval/proceedings-to-paper` (deterministic quote-anchored `EvidenceSpan` verification)
- Dec 4 & Dec 9, 2026 `#every-jury-ever` sync notes, 27 Google Doc comments, and 47-paper pilot sheet.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

FieldStatus = Literal["set", "provider_default", "rejected_by_model", "not_reported"]
FieldSource = Literal["run_log", "paper", "code_default", "inferred"]


class GenerationArgProvenance(BaseModel):
    status: FieldStatus = Field(
        ...,
        description="Whether the arg was explicitly set, left at provider default, rejected by model, or not reported.",
    )
    source: FieldSource | None = Field(
        default=None,
        description="Where the setting was observed (run_log, paper, code_default, inferred).",
    )


class InferenceEngine(BaseModel):
    """Matches upstream EEE v0.4.0_dev `InferenceEngine`."""

    name: str | None = Field(default=None, description="Local inference engine name (e.g. vLLM, Ollama).")
    version: str | None = Field(default=None, description="Version of the inference engine.")


class GenerationArgs(BaseModel):
    """Superset of upstream EEE v0.4.0_dev `GenerationArgs` plus judge `seed`."""

    temperature: float | None = Field(default=None, description="Sampling temperature.")
    top_p: float | None = Field(default=None, description="Nucleus sampling parameter.")
    top_k: float | None = Field(default=None, description="Top-k sampling parameter.")
    max_tokens: int | None = Field(default=None, ge=1, description="Maximum output tokens.")
    reasoning: bool | None = Field(
        default=None, description="Whether reasoning / thinking mode was enabled."
    )
    reasoning_effort: str | None = Field(
        default=None,
        description="Reasoning effort requested (e.g. none, low, medium, high, xhigh).",
    )
    verbosity: str | None = Field(default=None, description="Verbosity level requested for output.")
    max_reasoning_tokens: int | None = Field(
        default=None, ge=1, description="Maximum reasoning/thinking token budget."
    )
    seed: int | None = Field(default=None, description="Random seed if specified (judge extension).")


class JudgeModelInfo(BaseModel):
    """Aligned with upstream EEE v0.4.0_dev `ModelInfo` field names & axes."""

    name: str = Field(..., description="Human-readable model name as reported in the paper/code.")
    id: str | None = Field(
        default=None,
        description=(
            "Requested model identifier in EEE developer/model or HF format "
            "(e.g. openai/gpt-4o-2024-08-06, meta-llama/Llama-3.1-8B-Instruct). May be an alias."
        ),
    )
    developer: str | None = Field(default=None, description="Model developer organization (e.g. OpenAI, Google).")
    inference_platform: str | None = Field(
        default=None,
        description="Hosted API / platform used to call the judge (e.g. OpenAI, OpenRouter, Bedrock, Azure AI Foundry).",
    )
    inference_engine: InferenceEngine | None = Field(
        default=None, description="Local inference engine when self-deployed (e.g. vLLM, TransformerLens)."
    )
    deployment_type: Literal["self_deployed", "externally_managed", "unknown"] = Field(
        default="unknown",
        description="Matches EEE v0.4.0 ModelInfo.additional_details.deployment_type.",
    )
    model_availability: Literal["open_weights", "closed_weights", "unknown"] = Field(
        default="unknown",
        description="Matches EEE v0.4.0 ModelInfo.additional_details.model_availability.",
    )
    is_finetuned_judge: bool | None = Field(
        default=None,
        description="True when the judge was specifically fine-tuned/LoRA-trained (vs off-the-shelf prompted).",
    )


class UnreadableVerdicts(BaseModel):
    count: int | None = Field(default=None, ge=0, description="Number of unreadable, empty, or filtered judge outputs.")
    total_calls: int | None = Field(
        default=None, ge=1, description="Exact denominator of total judge calls over which `count` was measured."
    )
    rate: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Fraction of calls yielding unreadable/filtered verdicts."
    )
    handling: Literal[
        "dropped", "counted_as_fail", "retried", "abstained", "imputed", "other", "not_reported"
    ] = "not_reported"
    notes: str | None = Field(default=None, description="Scope clarification (e.g. per-view vs all-views denominator).")

    @model_validator(mode="after")
    def check_counts_and_rate(self) -> UnreadableVerdicts:
        if self.count is not None and self.total_calls is not None:
            if self.count > self.total_calls:
                raise ValueError(f"unreadable_verdicts.count ({self.count}) > total_calls ({self.total_calls})")
            expected_rate = self.count / self.total_calls
            if self.rate is not None and not math.isclose(self.rate, expected_rate, abs_tol=0.005):
                raise ValueError(
                    f"unreadable_verdicts.rate ({self.rate}) inconsistent with count/total_calls ({expected_rate:.6f})"
                )
        return self


class InputPromptSpec(BaseModel):
    status: Literal["full_provided", "partial_or_schematic", "code_only", "not_reported"] = "not_reported"
    system_prompt: str | None = None
    template_text: str | None = Field(
        default=None, description="Verbatim unfilled judge prompt template when available."
    )
    template_sha256: str | None = Field(
        default=None, description="SHA-256 hex digest of UTF-8 unfilled template text (auto-computed if template_text given)."
    )
    source_ref: str | None = Field(
        default=None, description="Where the prompt lives (e.g. 'App. K', 'Fig. 10', GitHub file+lines)."
    )
    rationale: Literal["requested", "forbidden", "mixed", "not_stated"] = "not_stated"
    uses_few_shot_examples: Literal["yes", "no", "mixed", "not_reported"] = "not_reported"
    n_shots: int | None = Field(default=None, ge=0)
    uses_reference_answers: Literal["yes", "no", "partial", "not_reported"] = "not_reported"
    prompt_origin: Literal["author_written", "adopted", "optimized_or_generated", "not_reported"] = "not_reported"

    @model_validator(mode="after")
    def compute_template_hash(self) -> InputPromptSpec:
        if self.template_text and not self.template_sha256:
            self.template_sha256 = hashlib.sha256(self.template_text.encode("utf-8")).hexdigest()
        return self


class JudgeConfig(BaseModel):
    """Per-judge record; keeps `model_info` pure EEE while adding Issue #324 judge provenance."""

    model_info: JudgeModelInfo
    served_model_id: str | None = Field(
        default=None,
        description="Exact snapshot/version ID actually returned by the provider (Issue #324).",
    )
    judged_at: str | None = Field(
        default=None, description="ISO date or month when judge calls were executed (doc comment [d])."
    )
    generation_args: GenerationArgs = Field(default_factory=GenerationArgs)
    generation_args_status: dict[str, GenerationArgProvenance] = Field(default_factory=dict)
    weight: float | None = None
    calls_per_item: int | None = Field(default=None, ge=1)
    items_per_call: int | None = Field(default=None, ge=1)
    unreadable_verdicts: UnreadableVerdicts | None = None
    input_prompt: InputPromptSpec | None = Field(
        default=None, description="Per-judge prompt override when judges use different prompts."
    )


class AggregationSpec(BaseModel):
    method: Literal[
        "none",
        "majority_vote",
        "unanimous_agreement",
        "average",
        "weighted_average",
        "weighted_sum",
        "median",
        "max",
        "min",
        "threshold_conjunction",
        "round_robin_average",
        "deliberation_consensus",
        "learned_aggregator",
        "other",
        "not_reported",
    ] = "none"
    over: Literal[
        "single_call", "judges", "samples", "orderings", "prompts", "rules", "mixed", "not_reported"
    ] = "single_call"
    n: int | None = Field(default=None, ge=1, description="Number of aggregated votes/samples/judges/rules.")
    order_handling: Literal["fixed", "random", "swapped_both", "not_applicable", "not_reported"] = "not_reported"
    disagreement_handling: str | None = Field(
        default=None,
        description="How ties, splits, or abstentions are handled (e.g. 'drop item if judges disagree', 'count as tie=0.5').",
    )
    notes: str | None = None


class RubricSpec(BaseModel):
    has_rubric: Literal["yes", "no", "partial", "not_reported"] = "not_reported"
    completeness: Literal["full_given", "partial_given", "not_given", "not_applicable"] = "not_applicable"
    structure: Literal["flat", "hierarchical", "multi_stage", "per_item_rules", "not_applicable", "not_reported"] = (
        "not_applicable"
    )
    source: Literal["author_defined", "adopted", "model_generated", "mixed", "not_applicable", "not_reported"] = (
        "not_applicable"
    )
    is_validated: Literal["yes", "no", "not_reported", "not_applicable"] = "not_applicable"
    details: str | None = None


class CalibrationSpec(BaseModel):
    is_calibrated: Literal["yes", "no", "not_reported"] = "not_reported"
    method: str | None = Field(
        default=None,
        description="e.g. PPI/evalstats, Rogan-Gladen, Rasch adjustment, conformal intervals, prompt tuning on gold set.",
    )
    validation_separated_from_calibration: Literal["yes", "no", "not_reported", "not_applicable"] = "not_applicable"


class AnnotatorSpec(BaseModel):
    count: int | None = Field(default=None, ge=1)
    kind: Literal["authors", "domain_experts", "crowdworkers", "native_speakers", "mixed", "not_reported"] = (
        "not_reported"
    )


class ExpertBaselineSpec(BaseModel):
    """Structured human validation block aligned with Issue #414, comment [j], and `evalstats` Box 1."""

    status: Literal["reported", "not_reported"] = "not_reported"
    n_items: int | None = Field(default=None, ge=1)
    sampling_method: Literal["random", "stratified", "convenience", "full_dataset", "not_reported"] = "not_reported"
    annotators: AnnotatorSpec | None = None
    rater_blinding: Literal["blinded_to_judge", "shown_judge_output", "not_reported"] = "not_reported"
    adjudication_method: str | None = Field(
        default=None, description="How multi-annotator disagreements were settled (e.g. majority, consensus, averaged)."
    )
    agreement_statistic: str | None = Field(
        default=None, description="e.g. cohen_kappa, fleiss_kappa, qwk, accuracy, pearson_r, spearman_rho, icc, macro_f1."
    )
    judge_human_agreement: str | None = Field(
        default=None, description="Reported judge-human agreement value(s) or range."
    )
    human_human_agreement: str | None = Field(
        default=None, description="Reported inter-annotator agreement, or 'not_reported'."
    )
    judge_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    human_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    same_input_as_judge: Literal["yes", "no", "not_reported"] = "not_reported"
    validation_separated_from_tuning: Literal["yes", "no", "not_reported", "not_applicable"] = "not_applicable"
    notes: str | None = None


class AutomaticBaselineSpec(BaseModel):
    status: Literal["reported", "not_reported"] = "not_reported"
    baseline_types: list[
        Literal["alternative_llm_judge", "llm_jury", "programmatic_or_unit_tests", "lexical_metric", "other"]
    ] = Field(default_factory=list)
    models_or_tools: list[str] = Field(default_factory=list)
    notes: str | None = None


class ValidationSpec(BaseModel):
    has_validation: Literal["yes", "no", "indirect_only", "not_reported"] = "not_reported"
    checks_performed: list[str] = Field(
        default_factory=list,
        description="Validation tests run (e.g. human agreement, test-retest, order-swap, perturbation, prompt ablation).",
    )
    notes: str | None = None


class EvidenceSpan(BaseModel):
    """Evidence anchor modeled on `proceedings-to-paper` deterministic provenance."""

    field: str = Field(..., description="Dot-path schema field supported by this quote.")
    page_number: int | None = Field(default=None, ge=1, description="1-indexed PDF page number containing the quote.")
    location: str = Field(..., description="Page number, section, table, or appendix reference.")
    quote: str = Field(..., min_length=5, description="Short verbatim quote from the paper supporting the extracted value.")
    quote_sha256: str | None = Field(
        default=None, description="SHA-256 hex digest of whitespace-normalized quote (set deterministically)."
    )
    quote_verified: bool | None = Field(
        default=None, description="Set locally by deterministic verifier against frozen PDF page text (never trusted from LLM)."
    )

    @model_validator(mode="after")
    def populate_quote_hash(self) -> EvidenceSpan:
        norm = " ".join(self.quote.split())
        self.quote_sha256 = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        return self


PanelTopology = Literal[
    "single_judge",
    "repeated_sampling_same_model",
    "multi_model_jury",
    "multi_agent_deliberation",
    "multi_judge_comparison",
    "chained_or_hierarchical",
    "round_robin_panel",
    "not_reported",
]


class LlmScoringSetup(BaseModel):
    setup_id: str = Field(..., description="Short identifier within the paper (e.g. 'main_judge', 'hack_grader').")
    judge_use: Literal[
        "evaluation", "meta_evaluation", "data_filtering", "data_generation", "reward_modeling", "other"
    ] = "evaluation"
    task_description: str = Field(..., description="What the judge evaluates in this setup.")
    task_domain: str = Field(..., description="Domain(s) or benchmark(s) evaluated.")
    panel_topology: PanelTopology
    is_multi_model_jury: bool = Field(
        ...,
        description="Strict Dec 9 definition: True ONLY when >=2 distinct judge models are aggregated or deliberate into one verdict.",
    )
    uses_multi_call_aggregation: bool = Field(
        default=False,
        description="True when >1 judge call per item (across models, samples, orderings, prompts, or rules) is aggregated into a score/verdict.",
    )
    is_jury: bool = Field(
        ...,
        description="Top-level filter flag: matches is_multi_model_jury (strict Dec 9 definition); inspect panel_topology and uses_multi_call_aggregation for same-model ensembles.",
    )
    labeling_type: Literal[
        "binary",
        "pairwise",
        "absolute_score",
        "listwise",
        "categorical_or_multiclass",
        "probability_or_logits",
        "other",
        "not_reported",
    ]
    labeling_scale_details: str | None = Field(
        default=None,
        description="Exact scale/labels (e.g. '0-3 + error type', '5-point A>>B to B>>A', 'pass/fail/insufficient').",
    )
    label_postprocessing: str | None = Field(
        default=None,
        description="Post-processing or label collapse (e.g. '4-way collapsed to binary ASR', '0-100 mapped to 0-18 German law grade').",
    )
    output_format: Literal[
        "json", "free_text_with_tag", "single_token_or_word", "numeric_or_logits", "mixed", "other", "not_reported"
    ]
    output_format_details: str | None = None
    judges: list[JudgeConfig] = Field(..., min_length=1)
    shared_input_prompt: InputPromptSpec = Field(default_factory=InputPromptSpec)
    aggregation: AggregationSpec = Field(default_factory=AggregationSpec)
    rubric: RubricSpec = Field(default_factory=RubricSpec)
    calibration: CalibrationSpec = Field(default_factory=CalibrationSpec)
    validation: ValidationSpec = Field(default_factory=ValidationSpec)
    expert_baseline: ExpertBaselineSpec = Field(default_factory=ExpertBaselineSpec)
    automatic_baseline: AutomaticBaselineSpec = Field(default_factory=AutomaticBaselineSpec)
    judge_generated_evaluated_data: Literal["yes", "no", "partial", "not_reported"] = "not_reported"
    judgments_reused_from_prior_work: bool = False
    additional_details: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_topology_consistency(self) -> LlmScoringSetup:
        if self.panel_topology == "multi_model_jury" and not self.is_multi_model_jury:
            raise ValueError("panel_topology='multi_model_jury' requires is_multi_model_jury=True")
        if self.panel_topology in ("single_judge", "multi_judge_comparison") and self.is_multi_model_jury:
            raise ValueError(f"panel_topology={self.panel_topology!r} is incompatible with is_multi_model_jury=True")
        if self.is_jury != self.is_multi_model_jury:
            raise ValueError(
                f"is_jury ({self.is_jury}) must match is_multi_model_jury ({self.is_multi_model_jury}) "
                "under strict Dec 9 definition; use uses_multi_call_aggregation for same-model ensembles."
            )
        if self.panel_topology == "multi_model_jury" and not self.uses_multi_call_aggregation:
            self.uses_multi_call_aggregation = True
        return self


class EveryJuryEverPaperRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="0.2.0-draft")
    paper_id: str = Field(..., description="arXiv ID, ACL Anthology ID, DOI, or sheet ID.")
    paper_title: str
    paper_authors_year: str | None = None
    paper_url: str | None = None
    code_url: str | None = None
    paper_type: Literal["meta_eval", "application", "both", "other"]
    total_judge_setups_in_paper: int | None = Field(
        default=None,
        ge=1,
        description="Total distinct judge setups mentioned anywhere in the paper (must be >= len(llm_scoring_setups)).",
    )
    llm_scoring_setups: list[LlmScoringSetup] = Field(..., min_length=1)
    evidence: list[EvidenceSpan] = Field(
        default_factory=list,
        description="Verbatim evidence quotes with page/section locations supporting extracted fields.",
    )
    extraction_notes: str | None = None

    @model_validator(mode="after")
    def check_setup_count_consistency(self) -> EveryJuryEverPaperRecord:
        if self.total_judge_setups_in_paper is not None and self.total_judge_setups_in_paper < len(
            self.llm_scoring_setups
        ):
            raise ValueError(
                f"total_judge_setups_in_paper ({self.total_judge_setups_in_paper}) < "
                f"len(llm_scoring_setups) ({len(self.llm_scoring_setups)})"
            )
        return self


def export_json_schema(out_path: Path) -> None:
    schema = EveryJuryEverPaperRecord.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://evalevalai.com/schemas/every_jury_ever_v0.2.schema.json"
    out_path.write_text(json.dumps(schema, indent=2) + "\n")


if __name__ == "__main__":
    out = Path(__file__).parent / "every_jury_ever_v0.2.schema.json"
    export_json_schema(out)
    print(f"Wrote JSON Schema to {out} ({out.stat().st_size} bytes)")
