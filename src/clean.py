"""Step 3: clean the Docling Markdown before chunking.

Fixes the four problems we saw in the parsed AI Act:
  1. Soft hyphens:  "Regu\u00ad lation" -> "Regulation"
  2. EUR-Lex consolidation markers: lines like "## ▼M1" / "## ▼B" and inline ►M1 / ◄
  3. Article/annex headings that Docling left as plain text ("Article 55")
     are turned into real headings ("## Article 55").
  4. Runs of blank lines are collapsed.
Then it checks that every article 1..113 is present.

Run:  python src/clean.py en      (or: de)
In:   data/processed/ai_act_en.md
Out:  data/processed/ai_act_en.clean.md
"""
import re
import sys
from pathlib import Path

# Words used in headings, per language.
WORDS = {
    "en": {"article": "Article", "annex": "ANNEX"},
    "de": {"article": "Artikel", "annex": "ANHANG"},
}
N_ARTICLES = 113  # numbered articles in the AI Act (inserted ones like 4a come on top)


def clean(text: str, lang: str) -> tuple[str, dict]:
    w = WORDS[lang]
    stats = {}

    # 1. Soft hyphen (U+00AD) plus the line-break space Docling left after it.
    text, stats["soft_hyphens_removed"] = re.subn(r"\u00ad\s*", "", text)

    # 2a. Lines that contain only a consolidation marker, e.g. "## ▼M1", "▼B".
    text, stats["marker_lines_removed"] = re.subn(
        r"^#*[ \t]*[▼►◄][ \t]*[A-Z]?\d*[ \t]*$\n?", "", text, flags=re.MULTILINE
    )
    # 2b. Markers inside running text, e.g. "►M1 some text ◄".
    text, stats["inline_markers_removed"] = re.subn(
        r"[▼►◄](?:\s*(?:B|[A-Z]\d+)\b)?\s?", "", text
    )

    # 3. A line that is ONLY "Article 55" (with or without leading #) becomes a heading.
    #    References inside sentences ("... referred to in Article 55 ...") don't match,
    #    because the line has other words on it.
    #    [ \t] instead of \s so the pattern never swallows the following newline.
    #
    # 3a. Docling sometimes puts heading and title on one line:
    #     "## Article 15 Accuracy, robustness and cybersecurity"
    #     -> "## Article 15" + "## Accuracy, robustness and cybersecurity"
    #     Only lines starting with ## are touched, so sentences like
    #     "Article 18 of Regulation (EU) 2019/1020 shall apply..." stay as they are.
    text, stats["merged_headings_split"] = re.subn(
        rf"^##[ \t]*({w['article']}[ \t]+\d+[a-z]?)[ \t]+(\S.*)$", r"## \1\n\n## \2", text, flags=re.MULTILINE
    )
    plain_article = rf"^({w['article']}[ \t]+\d+[a-z]?)[ \t]*$"
    stats["article_headings_promoted"] = len(re.findall(plain_article, text, flags=re.MULTILINE))
    text = re.sub(rf"^(?:#+[ \t]*)?({w['article']}[ \t]+\d+[a-z]?)[ \t]*$", r"## \1", text, flags=re.MULTILINE)
    text = re.sub(rf"^(?:#+[ \t]*)?({w['annex']}[ \t]+[IVXLC]+[a-z]?)[ \t]*$", r"## \1", text, flags=re.MULTILINE)

    # 4. At most one blank line in a row.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, stats


def check(text: str, lang: str) -> None:
    w = WORDS[lang]
    found = re.findall(rf"^## {w['article']}\s+(\d+[a-z]?)\s*$", text, flags=re.MULTILINE)
    numbers = {int(re.match(r"\d+", a).group()) for a in found}
    missing = sorted(set(range(1, N_ARTICLES + 1)) - numbers)
    inserted = [a for a in found if not a.isdigit()]
    dupes = sorted({a for a in found if found.count(a) > 1})
    annexes = re.findall(rf"^## {w['annex']}\s+([IVXLC]+[a-z]?)\s*$", text, flags=re.MULTILINE)

    print(f"Article headings: {len(found)}  (inserted by amendments: {', '.join(inserted) or 'none'})")
    print(f"Missing articles: {missing or 'none'}")
    print(f"Duplicate headings: {dupes or 'none'}")
    print(f"Annex headings: {len(annexes)} -> {' '.join(annexes)}")


if __name__ == "__main__":
    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    src = Path(f"data/processed/ai_act_{lang}.md")
    out = Path(f"data/processed/ai_act_{lang}.clean.md")

    cleaned, stats = clean(src.read_text(encoding="utf-8"), lang)
    out.write_text(cleaned, encoding="utf-8")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"Wrote {out} ({len(cleaned):,} chars)\n")
    check(cleaned, lang)
