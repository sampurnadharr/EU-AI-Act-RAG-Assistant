"""Day 1-2: turn the AI Act PDF into clean Markdown with Docling.

Why: PDFs store text as positioned glyphs, not as paragraphs and headings.
Docling reconstructs the reading order, headings and tables, so that
"Article 6" becomes a real heading we can split on tomorrow.

Run:  python src/parse_pdf.py data/raw/ai_act_en.pdf
Out:  data/processed/ai_act_en.md
"""
import re
import sys
import time
from pathlib import Path

from docling.document_converter import DocumentConverter

src = Path(sys.argv[1])
out = Path("data/processed") / (src.stem + ".md")

start = time.time()
converter = DocumentConverter()          # first run downloads layout models
result = converter.convert(src)
markdown = result.document.export_to_markdown()
out.write_text(markdown, encoding="utf-8")
print(f"Wrote {out} ({len(markdown):,} chars) in {time.time() - start:.0f}s")

# Quick quality check: did we keep the article structure?
# The AI Act has 113 articles; count how many "Article N" headings survived.
articles = set(re.findall(r"^#+\s*Article\s+(\d+)", markdown, flags=re.MULTILINE))
print(f"Found {len(articles)} distinct 'Article N' headings (expect about 113).")
if len(articles) < 100:
    print("Fewer than expected -> open the .md and look at how articles appear;")
    print("we will adapt the article-splitting regex tomorrow.")
