"""Build compact, SHA-256-frozen full-paper text cache for all directly open-access gold papers.

Streams each non-local open-access PDF to a single temporary file `/tmp/eje_stream.pdf`,
extracts per-page text via Poppler `pdftotext`, computes its SHA-256 digest, saves compact
JSONL to `data/paper_texts_cache.jsonl` (~2.8 MB total), and immediately unlinks the temp PDF.

Also persists a frozen manifest (`data/corpus_manifest.json`) recording source URL, SHA-256,
page count, non-bibliography character count, and skip reason for inaccessible papers.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "schema"))
sys.path.insert(0, str(ROOT / "scripts"))

from gold_loader import load_gold_rows, to_open_access_pdf_url
from pdf_context import (
    PaperTextDoc,
    build_paper_context,
    extract_pdf_pages,
    load_text_cache,
    save_text_cache,
)

CACHE_PATH = ROOT / "data" / "paper_texts_cache.jsonl"
MANIFEST_PATH = ROOT / "data" / "corpus_manifest.json"
TMP_PDF = Path("/tmp/eje_stream.pdf")


def main() -> None:
    gold = load_gold_rows(ROOT / "data" / "pilot_annotations.csv")
    docs: dict[str, PaperTextDoc] = load_text_cache(CACHE_PATH)
    manifest: list[dict] = []

    for pid in sorted(gold, key=lambda x: int(x)):
        rows = gold[pid]
        title = rows[0].title
        orig_url = rows[0].url
        pdf_url = to_open_access_pdf_url(orig_url)
        local_pdf = ROOT / "data" / "pdfs" / f"P{pid}.pdf"

        if pid in docs and docs[pid].n_pages > 0 and sum(len(v) for v in docs[pid].pages.values()) > 2000:
            doc = docs[pid]
            ctx = build_paper_context(doc)
            manifest.append({
                "paper_id": f"P{pid}",
                "title": title,
                "n_gold_rows": len(rows),
                "source_url": orig_url,
                "pdf_url": pdf_url,
                "status": "cached",
                "pdf_sha256": doc.pdf_sha256,
                "n_pages": doc.n_pages,
                "bib_pages_filtered": len(ctx["pages_bib_filtered"]),
                "non_bib_chars": ctx["char_count"],
                "truncated_at_160k": ctx["truncated"],
            })
            continue

        if local_pdf.exists():
            doc = extract_pdf_pages(local_pdf, pid, source_url=orig_url)
            docs[pid] = doc
            ctx = build_paper_context(doc)
            print(f"LOCAL P{pid:2s}: {doc.n_pages:2d}p, non_bib={ctx['char_count']:6d}c, trunc={ctx['truncated']} ({title[:45]})", flush=True)
            manifest.append({
                "paper_id": f"P{pid}",
                "title": title,
                "n_gold_rows": len(rows),
                "source_url": orig_url,
                "pdf_url": pdf_url,
                "status": "local_pdf",
                "pdf_sha256": doc.pdf_sha256,
                "n_pages": doc.n_pages,
                "bib_pages_filtered": len(ctx["pages_bib_filtered"]),
                "non_bib_chars": ctx["char_count"],
                "truncated_at_160k": ctx["truncated"],
            })
            continue

        if not pdf_url:
            manifest.append({
                "paper_id": f"P{pid}",
                "title": title,
                "n_gold_rows": len(rows),
                "source_url": orig_url,
                "pdf_url": None,
                "status": "skipped_no_direct_pdf_url",
            })
            print(f"SKIP  P{pid:2s}: no direct OA PDF URL ({orig_url[:50]})", flush=True)
            continue

        try:
            req = urllib.request.Request(
                pdf_url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; EvalEvalResearchPilot/0.2)"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if not data.startswith(b"%PDF"):
                raise ValueError(f"Non-PDF payload ({data[:24]!r})")
            TMP_PDF.write_bytes(data)
            doc = extract_pdf_pages(TMP_PDF, pid, source_url=orig_url)
            TMP_PDF.unlink(missing_ok=True)

            total_chars = sum(len(v) for v in doc.pages.values())
            if total_chars < 2000:
                raise ValueError(f"Too little extracted text ({total_chars} chars)")

            docs[pid] = doc
            ctx = build_paper_context(doc)
            print(f"FETCH P{pid:2s}: {doc.n_pages:2d}p, non_bib={ctx['char_count']:6d}c, trunc={ctx['truncated']} ({title[:45]})", flush=True)
            manifest.append({
                "paper_id": f"P{pid}",
                "title": title,
                "n_gold_rows": len(rows),
                "source_url": orig_url,
                "pdf_url": pdf_url,
                "status": "streamed_to_text_cache",
                "pdf_sha256": doc.pdf_sha256,
                "n_pages": doc.n_pages,
                "bib_pages_filtered": len(ctx["pages_bib_filtered"]),
                "non_bib_chars": ctx["char_count"],
                "truncated_at_160k": ctx["truncated"],
            })
        except Exception as e:
            TMP_PDF.unlink(missing_ok=True)
            print(f"FAIL  P{pid:2s}: {str(e)[:80]} ({pdf_url[:55]})", flush=True)
            manifest.append({
                "paper_id": f"P{pid}",
                "title": title,
                "n_gold_rows": len(rows),
                "source_url": orig_url,
                "pdf_url": pdf_url,
                "status": f"fetch_failed: {str(e)[:120]}",
            })

    save_text_cache(docs, CACHE_PATH)
    MANIFEST_PATH.write_text(json.dumps({
        "n_gold_papers_total": len(gold),
        "n_cached_papers": len(docs),
        "n_gold_setups_in_cached_papers": sum(len(gold[p]) for p in docs),
        "cache_size_bytes": CACHE_PATH.stat().st_size,
        "papers": manifest,
    }, indent=2) + "\n")
    print(
        f"\nDONE: {len(docs)}/{len(gold)} papers cached "
        f"({sum(len(gold[p]) for p in docs)} gold judge setups) -> "
        f"{CACHE_PATH.name} ({CACHE_PATH.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
