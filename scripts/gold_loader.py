"""Audited gold-CSV loader, normalizers, and PDF-vs-code provenance classifier.

Fixes all Part-1 audit defects found in pilot_annotations.csv parsing:
1. Drops blank numeric rows (CSV lines 83-85 had empty rows with pid='47').
2. Normalizes 'NA', 'partial', 'Indirect only', and '(code)'-only annotations cleanly.
3. Fixes `norm_rationale_gold` short-circuit bug on 'Not reported; ... has rationale' and 'reasoning included'.
4. Separates strict multi-model jury (Dec 9 definition) from broad sheet `Is jury?` (includes repeated sampling / order swaps / multi-rule conjunction).
5. Supports multi-label gold `labeling_type` sets for hybrid setups (e.g. absolute score -> pairwise).
6. Comprehensive model-family tokenizer covering all 47 papers (0 empty parses on named-model rows, resolves 'Same N judges as the row above', strips code-only model-conflict overrides).
7. Tags every gold cell as PDF-verifiable vs code-only / paper-code-conflict so PDF-only extractors are evaluated fairly.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Canonical column names from pilot_annotations.csv (after collapsing embedded newlines)
COL_ANNOTATOR = "Annotator"
COL_TITLE = "Paper Title"
COL_AUTHORS = "Paper author, Year"
COL_URL = "URL"
COL_CODE = "Code"
COL_USE = "What is the judge being used for?"
COL_PAPER_TYPE = "Paper type (Meta-eval / Application / Other)"
COL_DOMAIN = "Task domain"
COL_LABELING = "Labeling type (pairwise; absolute score; binary; other)"
COL_OUTPUT_FORMAT = "Output format"
COL_IS_JURY = "Is jury?"
COL_EXAMPLES = "Uses examples?"
COL_REF = "Uses reference answers?"
COL_RUBRIC = "Uses rubric?"
COL_VAL = "Has validation?"
COL_HUMAN = "Has human baseline?"
COL_AUTO = "Has automatic baseline?"
COL_MODELS = "Model(s)"
COL_PROMPT = "Prompt/Guidelines"
COL_NOTES = "Notes"


CODE_ONLY_MARKERS = (
    "(code)",
    "from code:",
    "code:",
    "code -",
    "code differs",
    "code default",
    "code sets",
    "not in paper",
    "not reported in paper",
    "not described in the paper",
    "not printed",
    "tau2-bench code",
    "in the code",
    "in code",
    "repo contains",
    "config.yaml",
    "config files in the repo",
)


def is_code_sourced_cell(raw: str) -> bool:
    """True when the human annotator explicitly derived part or all of the cell from GitHub code."""
    low = (raw or "").lower()
    # Mask domain phrases like 'code generation' / 'code repair' so they never trigger code-repo detection
    low = re.sub(
        r"\bcode\s*(?:gen\w*|repair|solution|perturbation|task|eval\w*|judge|bench|execution|snippet|block|review|base)\b",
        "",
        low,
    )
    return any(m in low for m in CODE_ONLY_MARKERS)


def is_strictly_code_only_cell(raw: str) -> bool:
    """True when the PDF itself does NOT report the field and the gold value comes solely from code."""
    low = (raw or "").lower()
    if "paper: not reported" in low or "not described in the paper" in low:
        return True
    if low.startswith("(code)") or low.startswith("from code:"):
        return True
    if re.search(r"paper:\s*label only\.\s*\(code\)", low):
        return True
    if re.search(r"not reported in paper.*in the code", low):
        return True
    return False


def paper_only_text(raw: str) -> str:
    """Strip '(code) ...' / 'Code differs: ...' / 'Paper gives no settings; code: ...' suffixes."""
    s = (raw or "").strip()
    if re.match(r"^(?:from\s+code:|(?:\(code\)))", s, flags=re.IGNORECASE):
        return ""
    # Strip explicit paper-vs-code divergence or code-only addendum clauses
    s = re.split(
        r"(?:\bcode differs\b|\(code\)|\bthe cited .*?code defaults|"
        r"\bpaper gives no settings;\s*code:|(?:\bbut:\s*)?\bcode:\s*|"
        r"\(tau2-bench code\b)",
        s,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return s.strip()


def norm_yn(raw: str, *, allow_partial_as_yes: bool = True, allow_indirect_as_yes: bool = True) -> str:
    s = (raw or "").strip().lower()
    if not s:
        return "missing"
    if re.match(r"^(unclear|not reported|n/a|na|nr)\b", s):
        return "unclear"
    if re.match(r"^partial\b", s):
        return "yes" if allow_partial_as_yes else "partial"
    if re.match(r"^indirect\b", s):
        return "yes" if allow_indirect_as_yes else "indirect_only"
    if re.match(r"^y(\b|es|,|:|;|\s|\(|\*)", s):
        return "yes"
    if re.match(r"^n(\b|o|,|:|;|\s|\(|\*)", s):
        return "no"
    return "other"


def norm_paper_type(raw: str) -> str:
    s = (raw or "").strip().lower()
    if not s:
        return "missing"
    has_meta = "meta" in s
    has_app = "app" in s or "benchmark" in s
    if has_meta and has_app:
        return "both"
    if has_meta:
        return "meta_eval"
    if has_app:
        return "application"
    return "other"


def norm_labeling_set(raw: str) -> tuple[str, set[str]]:
    """Return (primary_label, acceptable_labels_set) to handle composite gold descriptions fairly."""
    s = (raw or "").strip().lower()
    if not s:
        return "missing", set()
    # Strip parenthetical/note references to OTHER setups (e.g., P19: 'the second setup uses "WB-Score" ...')
    s = re.split(r"\bthe second setup uses\b", s, maxsplit=1)[0].strip()
    labels: set[str] = set()
    if "probab" in s or "logit" in s or "log-odds" in s:
        labels.add("probability_or_logits")
    if "pairwise" in s:
        labels.add("pairwise")
    if "binary" in s or "yes/no" in s or "yes / no" in s or "pass/fail" in s:
        labels.add("binary")
    if any(
        k in s
        for k in (
            "absolute", "pointwise", "likert", "0 to", "0-7", "0-5", "0-4", "0-3", "0-100",
            "1-5", "1-10", "1 to 5", "1 to 10", "ten point", "5 level ordinal", "percentage",
        )
    ):
        labels.add("absolute_score")
    if "listwise" in s:
        labels.add("listwise")
    if any(k in s for k in ("categorical", "multiclass", "4-level", "4 labels", "pass / fail / insufficient", "extracts policy sets")):
        labels.add("categorical_or_multiclass")
    if not labels:
        labels.add("categorical_or_multiclass")

    # Primary label: pick the earliest-occurring canonical label in the leading clause (before 'turned into' / 'plus' / ';' / ',' / '+' / '\n')
    lead = re.split(r"(?:turned into|\bplus\b|;|,|\+|\n)", s, maxsplit=1)[0]
    lead_patterns: list[tuple[str, str]] = [
        ("pairwise", r"pairwise"),
        ("binary", r"binary|yes\s*/\s*no|pass\s*/\s*fail"),
        ("absolute_score", r"absolute|pointwise|likert"),
        ("probability_or_logits", r"probab|logit|log-odds"),
        ("listwise", r"listwise"),
        ("categorical_or_multiclass", r"other|categorical|multiclass"),
    ]
    earliest: tuple[int, str] | None = None
    for label_name, pat in lead_patterns:
        m = re.search(pat, lead)
        if m and (earliest is None or m.start() < earliest[0]):
            earliest = (m.start(), label_name)
    primary = earliest[1] if earliest is not None else sorted(labels)[0]
    return primary, labels


def norm_rationale_gold(raw: str, *, pdf_only: bool = False) -> str:
    """Normalize gold Output format -> requested | forbidden | mixed | missing.

    If `pdf_only=True`, cells whose rationale was ONLY observed in code (while paper omitted format)
    return 'code_only' so PDF-only evaluation does not falsely penalize the extractor.
    """
    full_s = (raw or "").strip().lower()
    if not full_s:
        return "missing"
    if pdf_only and is_strictly_code_only_cell(full_s):
        return "code_only"

    s = paper_only_text(full_s).lower() if pdf_only else full_s
    if not s:
        return "code_only" if pdf_only else "missing"
    # Check explicit 'rationale ... NR / not reported' BEFORE positive rationale substring hits (fixes P10!)
    if re.search(r"rationale\s+(?:requirements?\s+)?(?:nr|not\s+reported|unknown)", s):
        return "missing"
    if "4 of the 8" in s or "mixed" in s or ("only without consensus" in s):
        return "mixed"
    if any(
        k in s
        for k in (
            "no explanation",
            "no rationale",
            "rationale excluded",
            "rationale forbidden",
            "forbids extra text",
            "no text and no rationale",
        )
    ):
        return "forbidden"
    if any(
        k in s
        for k in (
            "has rationale",
            "has cot",
            "cot prompt",
            "reasoning included",
            "with a brief reason",
            "free-text reasoning",
            "free-text explanation",
            "score and explanation",
            "with reasoning",
            "short reasons",
            "short reason",
            "explanation",
            "rationale",
        )
    ):
        return "requested"
    # Single-token / single-number / one-word outputs without explicit rationale wording
    if any(k in s for k in ("single token", "single integer", "a single number", "only \"pass\" or \"fail\"")):
        return "forbidden"
    if s.startswith(("not reported", "not shown", "unknown")):
        return "missing"
    return "missing"


def norm_jury_strict_and_broad(
    raw: str, *, use_text: str = "", notes_text: str = ""
) -> dict[str, str]:
    """Return both sheet broad `is_jury` AND strict Dec 9 `is_multi_model_jury` / `is_same_model_ensemble`.

    Resolves the documented annotator inconsistency across the 8 human annotators (e.g. Row 5 vs Row 13
    order-swaps, Row 3 vs Row 32 repeated sampling) and fixes bare-'Y' resolution using row context
    (P16: 'A jury of judges' -> multi-model yes; P21[0]: same-model MAD where 'Each model is also used as
    single judge' and raw PDF p. 3 states 'Within each run, the same model performs all judge roles' -> no).
    """
    broad = norm_yn(raw)
    low = (raw or "").strip().lower()
    use_low = (use_text or "").strip().lower()
    notes_low = (notes_text or "").strip().lower()
    if broad in ("missing", "unclear"):
        return {"broad": broad, "strict_multi_model": broad, "multi_call_agg": broad}

    # Explicit multi-model jury cues
    multi_model_cues = (
        "different models",
        "different judge models",
        "different families",
        "from 5 vendors",
        "2 models",
        "3 models",
        "5 models",
        "8 judges",
        "8 different models",
        "diverse",
        "a jury of judges",
        "multi-agent",
    )
    same_model_cues = (
        "same model",
        "one model",
        "same judge",
        "answer order swapped",
        "order swapped",
        "a and b swapped",
        "10 different prompts",
        "4 rubric prompts",
        "one call per rule",
        "7 runs",
        "5 samples",
        "3 or 7 claude sonnet 4",
        "3 claude sonnet 4",
    )

    is_same_model = any(c in low for c in same_model_cues)
    is_multi_model = any(c in low for c in multi_model_cues) and not is_same_model

    if broad == "yes":
        if is_multi_model:
            strict = "yes"
        elif is_same_model:
            strict = "no"
        elif low == "y":
            # Bare 'Y': distinguish genuine multi-model jury (P16: 'A jury of judges') from
            # same-model multi-agent debate (P21[0]: 'Each model is also used as single judge'; PDF p.3 same model)
            if "each model is also used as single judge" in notes_low or "same judge" in notes_low or "same model" in notes_low:
                strict = "no"
            elif "jury of judges" in use_low or "multi-model" in use_low:
                strict = "yes"
            else:
                strict = "unclear"
        else:
            strict = "unclear"
        multi_call = "yes"
    else:
        strict = "no"
        # Some 'N' rows still do order-swap or repeated sampling (P5, P10, P32, P34, P41[2])
        if any(k in low for k in ("swapped", "both orders", "16 samples", "16 bandit", "repeated judgments")):
            multi_call = "yes"
        else:
            multi_call = "no"

    return {"broad": broad, "strict_multi_model": strict, "multi_call_agg": multi_call}


# Ordered canonical model-family patterns (longest / most specific first)
_MODEL_PATTERNS: list[tuple[str, str | None]] = [
    (r"\bgpt[- ]?oss(?:[- ]?(?:120b|20b))?\b", "gpt-oss"),
    (r"\bgpt[- ]?o3[- ]?mini\b|\bo3[- ]?mini\b", "o3-mini"),
    (r"\bgpt[- ]?o1(?:[- ]?mini)?\b", "o1"),
    (r"\bgpt[- ]?4o[- ]?mini\b", "gpt-4o-mini"),
    (r"\bgpt[- ]?4o\b", "gpt-4o"),
    (r"\bgpt[- ]?4\.1[- ]?mini\b", "gpt-4.1-mini"),
    (r"\bgpt[- ]?4\.1\b", "gpt-4.1"),
    (r"\bgpt[- ]?4[- ]?turbo\b", "gpt-4-turbo"),
    (r"\bgpt[- ]?4\b", "gpt-4"),
    (r"\bgpt[- ]?5(?:\.\d)?[- ]?(?:mini|nano|sol)\b", None),  # capture specific
    (r"\bgpt[- ]?5(?:\.\d)?\b", None),
    (r"\bgpt[- ]?6(?:\.\d)?(?:[- ]?(?:sol|luna))?\b", None),
    (r"\bclaude[- ]?(?:opus|sonnet|haiku)[- ]?\d+(?:[\.\-]\d+)?\b", None),
    (r"\bclaude[- ]?\d+(?:[\.\-]\d+)?[- ]?(?:opus|sonnet|haiku|v\d)\b", None),
    (r"\bclaude[- ]?\d+(?:\.\d+)?\b", None),
    (r"\bgemini[- ]?v?\d+(?:\.\d+)?[- ]?(?:pro|flash[- ]?lite|flash|nano)\b", None),
    (r"\bgemini[- ]?(?:flash|pro)\b", None),
    (r"\bdeepseek[- ]?(?:v\d+(?:\.\d+)?(?:[- ]?(?:flash|pro))?|r1|chat(?:[- ]?v\d+(?:\.\d+)?)?|llm|grm)\b", None),
    (r"\bqwen[- ]?\d+(?:\.\d+)?(?:[- ]?vl)?\b", None),
    (r"\bqwen[- ]?plus\b", "qwen-plus"),
    (r"\bqwq\b", "qwq"),
    (r"\bllama[- ]?\d+(?:\.\d+)?\b", None),
    (r"\bgemma[- ]?\d+(?:\.\d+)?\b", None),
    (r"\bmistral(?:[- ]?(?:large|small|medium|7b|v\d(?:\.\d)?))?\b", "mistral"),
    (r"\bmixtral\b", "mixtral"),
    (r"\bphi[- ]?\d+(?:\.\d+)?\b", None),
    (r"\bgrok[- ]?\d+(?:[\.\-]\d+)?\b", None),
    (r"\bkimi(?:[- ]?k\d+(?:\.\d+)?)?\b", "kimi"),
    (r"\bglm[- ]?\d+(?:\.\d+)?\b", None),
    (r"\btrinity[- ]?large\b", "trinity-large"),
    (r"\bprometheus(?:[- ]?v?\d)?\b", "prometheus"),
    (r"\bskywork[- ]?critic\b", "skywork-critic"),
    (r"\bself[- ]?taught\b", "self-taught"),
    (r"\bjudgelrm\b", "judgelrm"),
    (r"\bcompassjudger\b", "compassjudger"),
    (r"\barmorm\b", "armorm"),
    (r"\bthink[- ]?j\b", "think-j"),
    (r"\bomni[- ]?judge\b", "omni-judge"),
    (r"\bmaster[- ]?rm\b", "master-rm"),
    (r"\bgeneral[- ]?verifier\b", "general-verifier"),
    (r"\bllamaguard[- ]?\d?\b", "llamaguard"),
]


def _canonicalize_model_match(raw_m: str) -> str:
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", raw_m)
    s = re.sub(r"[\s_]+", "-", s.strip().lower()).strip(".-")
    # Normalize claude-3.5-sonnet -> claude-sonnet-3.5 and claude-4.5-opus -> claude-opus-4.5
    m = re.match(r"^claude-(\d+(?:[\.\-]\d+)?)-(opus|sonnet|haiku)$", s)
    if m:
        s = f"claude-{m.group(2)}-{m.group(1).replace('-', '.')}"
    m2 = re.match(r"^claude-(opus|sonnet|haiku)-(\d+)-(\d+)$", s)
    if m2:
        s = f"claude-{m2.group(1)}-{m2.group(2)}.{m2.group(3)}"
    # Normalize gemini-v1.5-flash -> gemini-1.5-flash
    s = re.sub(r"^gemini-v(\d)", r"gemini-\1", s)
    # Normalize qwen-3.5 -> qwen3.5, gemma-3 -> gemma3, llama3.2 -> llama-3.2
    s = re.sub(r"^qwen-(\d)", r"qwen\1", s)
    s = re.sub(r"^gemma-(\d)", r"gemma\1", s)
    s = re.sub(r"^llama(\d)", r"llama-\1", s)
    # Normalize deepseek-chat-v3.1 -> deepseek-v3.1
    s = re.sub(r"^deepseek-chat-v(\d)", r"deepseek-v\1", s)
    # Normalize grok-4-20 -> grok-4
    s = re.sub(r"^grok-4-\d+$", "grok-4", s)
    return s


def extract_model_tokens(text: str, *, strip_code_conflicts: bool = False) -> set[str]:
    """Extract canonicalized model family tokens without trailing punctuation, Unicode-dash bugs, or non-idempotency."""
    src = paper_only_text(text) if strip_code_conflicts else (text or "")
    # Normalize Unicode hyphens/en-dashes/minus signs (e.g. U+2011 non-breaking hyphen emitted by gpt-oss-120b)
    low = re.sub(r"[\u2010-\u2015\u2212]", "-", src).lower()
    # Mask already-matched spans so 'gpt-4o-mini' doesn't ALSO emit 'gpt-4o' and 'gpt-4'
    masked = low
    found: set[str] = set()
    for pat, fixed in _MODEL_PATTERNS:
        for m in re.finditer(pat, masked):
            tok = fixed if fixed is not None else _canonicalize_model_match(m.group(0))
            if tok:
                found.add(tok)
        masked = re.sub(pat, lambda m: " " * len(m.group(0)), masked)
    return found


@dataclass(frozen=True)
class GoldSetupRow:
    paper_id: str
    row_index: int
    raw: dict[str, str]
    title: str
    url: str
    code_url: str
    annotator: str
    paper_type: str
    labeling_primary: str
    labeling_set: frozenset[str]
    is_jury_broad: str
    is_jury_strict: str
    uses_multi_call_agg: str
    uses_examples: str
    uses_reference_answers: str
    uses_rubric: str
    has_validation: str
    has_human_baseline: str
    has_automatic_baseline: str
    rationale_all: str
    rationale_pdf_only: str
    models_all: frozenset[str]
    models_pdf_only: frozenset[str]
    code_sourced_fields: frozenset[str]


def load_gold_rows(csv_path: Path) -> dict[str, list[GoldSetupRow]]:
    """Load and normalize all non-empty gold rows grouped by numeric paper ID."""
    by_pid_raw: dict[str, list[dict[str, str]]] = defaultdict(list)
    with csv_path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {csv_path}")
    header = [h.replace("\n", " ").strip() for h in rows[0]]
    for r in rows[1:]:
        if not r or not r[0].strip().isdigit():
            continue
        pid = r[0].strip()
        row_dict = {header[i]: (r[i].strip() if i < len(r) else "") for i in range(len(header))}
        # Guard against trailing blank rows with numeric ID (e.g. CSV lines 83-85 with pid='47')
        if not row_dict.get(COL_TITLE, "").strip() and not row_dict.get(COL_USE, "").strip():
            continue
        by_pid_raw[pid].append(row_dict)

    result: dict[str, list[GoldSetupRow]] = {}
    for pid, rlist in by_pid_raw.items():
        parsed_rows: list[GoldSetupRow] = []
        prev_models_all: set[str] = set()
        prev_models_pdf: set[str] = set()
        for idx, d in enumerate(rlist):
            lbl_prim, lbl_set = norm_labeling_set(d.get(COL_LABELING, ""))
            jury_info = norm_jury_strict_and_broad(
                d.get(COL_IS_JURY, ""),
                use_text=d.get(COL_USE, ""),
                notes_text=d.get(COL_NOTES, ""),
            )

            models_raw = d.get(COL_MODELS, "")
            models_all = extract_model_tokens(models_raw, strip_code_conflicts=False)
            models_pdf = extract_model_tokens(models_raw, strip_code_conflicts=True)
            # Resolve explicit back-reference ('Same 8 judges as the row above')
            if not models_all and "same" in models_raw.lower() and "above" in models_raw.lower() and prev_models_all:
                models_all = set(prev_models_all)
                models_pdf = set(prev_models_pdf)
            if models_all:
                prev_models_all = models_all
                prev_models_pdf = models_pdf or models_all

            code_fields: set[str] = set()
            field_col_map = {
                "labeling_type": COL_LABELING,
                "rationale": COL_OUTPUT_FORMAT,
                "uses_examples": COL_EXAMPLES,
                "uses_reference_answers": COL_REF,
                "uses_rubric": COL_RUBRIC,
                "judge_models": COL_MODELS,
                "prompt": COL_PROMPT,
            }
            for fname, col in field_col_map.items():
                if is_code_sourced_cell(d.get(col, "")):
                    code_fields.add(fname)

            parsed_rows.append(
                GoldSetupRow(
                    paper_id=pid,
                    row_index=idx,
                    raw=d,
                    title=d.get(COL_TITLE, ""),
                    url=d.get(COL_URL, ""),
                    code_url=d.get(COL_CODE, ""),
                    annotator=d.get(COL_ANNOTATOR, ""),
                    paper_type=norm_paper_type(d.get(COL_PAPER_TYPE, "")),
                    labeling_primary=lbl_prim,
                    labeling_set=frozenset(lbl_set),
                    is_jury_broad=jury_info["broad"],
                    is_jury_strict=jury_info["strict_multi_model"],
                    uses_multi_call_agg=jury_info["multi_call_agg"],
                    uses_examples=norm_yn(d.get(COL_EXAMPLES, "")),
                    uses_reference_answers=norm_yn(d.get(COL_REF, "")),
                    uses_rubric=norm_yn(d.get(COL_RUBRIC, ""), allow_partial_as_yes=True),
                    has_validation=norm_yn(d.get(COL_VAL, ""), allow_indirect_as_yes=True),
                    has_human_baseline=norm_yn(d.get(COL_HUMAN, "")),
                    has_automatic_baseline=norm_yn(d.get(COL_AUTO, "")),
                    rationale_all=norm_rationale_gold(d.get(COL_OUTPUT_FORMAT, ""), pdf_only=False),
                    rationale_pdf_only=norm_rationale_gold(d.get(COL_OUTPUT_FORMAT, ""), pdf_only=True),
                    models_all=frozenset(models_all),
                    models_pdf_only=frozenset(models_pdf or models_all),
                    code_sourced_fields=frozenset(code_fields),
                )
            )
        result[pid] = parsed_rows
    return result


def to_open_access_pdf_url(url: str) -> str | None:
    """Resolve an annotation-sheet paper URL to its direct open-access PDF URL when known."""
    u = (url or "").strip().rstrip("?")
    if not u:
        return None
    if "arxiv.org/abs/" in u:
        return u.replace("/abs/", "/pdf/") + ".pdf"
    if "arxiv.org/pdf/" in u:
        return u if u.endswith(".pdf") else u + ".pdf"
    if "aclanthology.org/" in u:
        return u if u.endswith(".pdf") else u.rstrip("/") + ".pdf"
    if "proceedings.iclr.cc" in u and "-Abstract-Conference.html" in u:
        return u.replace("/hash/", "/file/").replace("-Abstract-Conference.html", "-Paper-Conference.pdf")
    if "proceedings.mlr.press/v306/lu26o.html" in u:
        return "https://raw.githubusercontent.com/mlresearch/v306/main/assets/lu26o/lu26o.pdf"
    if "doi.org/10.1038/" in u:
        code = u.split("10.1038/")[1]
        return f"https://www.nature.com/articles/{code}.pdf"
    return None


def summarize_gold_sheet(csv_path: Path) -> dict[str, Any]:
    gold = load_gold_rows(csv_path)
    n_papers = len(gold)
    n_rows = sum(len(v) for v in gold.values())
    n_multi = sum(1 for v in gold.values() if len(v) > 1)
    n_code_papers = sum(1 for v in gold.values() if any(r.code_sourced_fields for r in v))
    return {
        "n_papers": n_papers,
        "n_rows": n_rows,
        "n_multi_row_papers": n_multi,
        "n_papers_with_code_sourced_fields": n_code_papers,
    }
