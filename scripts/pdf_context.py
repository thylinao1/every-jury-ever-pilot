"""Bibliography-aware full-document PDF text extractor and compact text cache.

Modeled on `evaleval/proceedings-to-paper` (`docs/architecture.md` step 2):
- Reads ALL pages of a PDF (never arbitrarily capping at 8-12 pages or 46k chars).
- Identifies and strips ONLY pure bibliography pages while preserving ALL appendices
  that follow References (fixes the Part-1 audit defect that dropped P43 Fig. 11,
  P8 p. 24, P25 Supplement §C, and P5 App. G pp. 20-21).
- Records explicit truncation/coverage telemetry (`pages_total`, `pages_bib_filtered`,
  `pages_included`, `truncated`) so nothing is ever cut silently.
- Supports a compact disk-friendly JSONL cache (~50 KB/paper).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader


@dataclass(frozen=True)
class PaperTextDoc:
    paper_id: str
    pdf_sha256: str
    source_url: str
    n_pages: int
    pages: dict[int, str]  # 1-indexed page_num -> cleaned text
    parser_backend: str = "pdftotext"


_BIB_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:\d+\.?\s*)?(?:references|bibliography|works cited)\s*(?:\n|$)",
    re.IGNORECASE,
)


def _clean_page_text(txt: str) -> str:
    txt = re.sub(r"[ \t]+", " ", txt or "")
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def extract_pdf_pages(pdf_path: Path, paper_id: str, source_url: str = "") -> PaperTextDoc:
    """Extract per-page text using Poppler `pdftotext` (matching proceedings-to-paper) with `pypdf` fallback."""
    raw_bytes = pdf_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()

    if shutil.which("pdftotext"):
        try:
            proc = subprocess.run(
                ["pdftotext", str(pdf_path), "-"],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            raw_pages = proc.stdout.split("\x0c")
            # pdftotext appends a trailing form-feed producing one final empty chunk
            if raw_pages and raw_pages[-1] == "":
                raw_pages = raw_pages[:-1]
            if raw_pages:
                pages = {idx: _clean_page_text(txt) for idx, txt in enumerate(raw_pages, 1)}
                return PaperTextDoc(
                    paper_id=paper_id,
                    pdf_sha256=sha,
                    source_url=source_url,
                    n_pages=len(raw_pages),
                    pages=pages,
                    parser_backend="pdftotext",
                )
        except Exception:
            pass

    reader = PdfReader(str(pdf_path))
    pages = {idx: _clean_page_text(page.extract_text() or "") for idx, page in enumerate(reader.pages, 1)}
    return PaperTextDoc(
        paper_id=paper_id,
        pdf_sha256=sha,
        source_url=source_url,
        n_pages=len(reader.pages),
        pages=pages,
        parser_backend="pypdf",
    )


def _looks_like_pure_bibliography_page(txt: str, in_bib: bool) -> tuple[bool, bool]:
    """Return (is_pure_bib_page, next_in_bib_state).

    Carefully preserves appendix pages appearing AFTER the bibliography (e.g. ACL/ICLR/NeurIPS/arXiv).
    """
    low = txt.lower()
    has_bib_head = bool(_BIB_HEADING_RE.search(txt[:2500]))
    # Detect bibliography density: many publication years (2015-2026) and citation markers
    year_hits = len(re.findall(r"\b(?:199\d|20[0-2]\d)[a-z]?\b", txt))
    bib_cues = (
        low.count("et al.")
        + low.count("proceedings of")
        + low.count("arxiv")
        + low.count("in proceedings")
        + low.count("association for computational linguistics")
        + low.count("advances in neural information")
    )
    is_dense_bib = (year_hits >= 14 and bib_cues >= 6) or (low.count("et al.") >= 12)

    # Check if an appendix/supplement section starts on this page
    has_appendix_start = bool(
        re.search(
            r"(?:^|\n)\s*(?:appendix\b|a\s+[A-Z][a-z]+|a\.1\s+|supplement(?:ary)?\s+(?:material|information|§))",
            txt,
            re.IGNORECASE,
        )
    )
    # Also check strong prompt/table signals indicating appendix content even if heading is quirky
    has_prompt_or_table = any(
        tag in low
        for tag in (
            "system prompt",
            "user prompt",
            "judge prompt",
            "scoring rubric",
            "you are an",
            "act as an impartial",
            "table ",
            "figure ",
        )
    )

    if has_bib_head:
        # Page starts the bibliography; keep it ONLY if it has substantial pre-reference text (>600 chars)
        m = _BIB_HEADING_RE.search(txt)
        pre_len = m.start() if m else 0
        if pre_len >= 600:
            return (False, True)
        # If appendix ALSO starts on same page, keep it and exit bib
        if has_appendix_start and m and txt[m.end():].lower().find("appendix") != -1:
            return (False, False)
        return (True, True)

    if in_bib:
        if has_appendix_start or (not is_dense_bib and has_prompt_or_table):
            return (False, False)
        if is_dense_bib:
            return (True, True)
        # Non-dense page after bib -> likely appendix or checklist; keep it!
        return (False, False)

    return (False, False)


JUDGE_KEYWORDS = [
    "judge", "jury", "juries", "rubric", "prompt", "annotat", "kappa",
    "agreement", "human", "temperature", "baseline", "appendix", "verifier",
    "grader", "scoring", "verdict", "rationale", "pairwise", "pointwise",
    "majority vote", "gpt-", "claude", "gemini", "qwen", "deepseek", "llama",
    "mistral", "reference answer", "few-shot", "zero-shot", "calibration",
]


def build_paper_context(doc: PaperTextDoc, max_chars: int = 200_000) -> dict[str, Any]:
    """Build full non-bibliography paper context; never silently drops appendices."""
    in_bib = False
    kept_pages: list[int] = []
    bib_pages: list[int] = []

    for pno in range(1, doc.n_pages + 1):
        txt = doc.pages.get(pno, "")
        if not txt:
            continue
        is_bib, in_bib = _looks_like_pure_bibliography_page(txt, in_bib)
        if is_bib:
            bib_pages.append(pno)
        else:
            kept_pages.append(pno)

    # Assemble all non-bibliography pages
    chunks = [f"=== [PAGE {p} / {doc.n_pages}] ===\n{doc.pages[p]}" for p in kept_pages]
    full_ctx = "\n\n".join(chunks)

    truncated = False
    selected_pages = list(kept_pages)
    if len(full_ctx) > max_chars:
        # Rare very long paper (>160k non-bib chars): keep first 3 pages + highest judge-density pages
        truncated = True
        scored: list[tuple[int, int]] = []
        for p in kept_pages:
            low = doc.pages[p].lower()
            hits = sum(min(low.count(k), 10) for k in JUDGE_KEYWORDS)
            if any(t in low for t in ("appendix", "prompt", "rubric", "table", "figure", "human", "kappa")):
                hits += 6
            scored.append((hits, p))

        chosen: set[int] = set()
        used = 0
        for p in kept_pages[:3]:
            chosen.add(p)
            used += len(doc.pages[p]) + 32
        for _, p in sorted(scored, key=lambda x: (-x[0], x[1])):
            if p in chosen:
                continue
            add_len = len(doc.pages[p]) + 32
            if used + add_len <= max_chars:
                chosen.add(p)
                used += add_len
        selected_pages = sorted(chosen)
        full_ctx = "\n\n".join(f"=== [PAGE {p} / {doc.n_pages}] ===\n{doc.pages[p]}" for p in selected_pages)

    return {
        "paper_id": doc.paper_id,
        "pdf_sha256": doc.pdf_sha256,
        "pages_total": doc.n_pages,
        "pages_bib_filtered": bib_pages,
        "pages_included": selected_pages,
        "char_count": len(full_ctx),
        "truncated": truncated,
        "context": full_ctx,
    }


def save_text_cache(docs: dict[str, PaperTextDoc], cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as f:
        for pid in sorted(docs, key=lambda x: int(x) if x.isdigit() else 999999):
            d = docs[pid]
            rec = {
                "paper_id": d.paper_id,
                "pdf_sha256": d.pdf_sha256,
                "source_url": d.source_url,
                "n_pages": d.n_pages,
                "pages": {str(k): v for k, v in sorted(d.pages.items())},
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_text_cache(cache_path: Path) -> dict[str, PaperTextDoc]:
    docs: dict[str, PaperTextDoc] = {}
    if not cache_path.exists():
        return docs
    with cache_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            docs[obj["paper_id"]] = PaperTextDoc(
                paper_id=obj["paper_id"],
                pdf_sha256=obj["pdf_sha256"],
                source_url=obj.get("source_url", ""),
                n_pages=obj["n_pages"],
                pages={int(k): v for k, v in obj["pages"].items()},
            )
    return docs
