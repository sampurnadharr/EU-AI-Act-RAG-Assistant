"""Step 4: two chunking strategies for the cleaned AI Act.

  fixed   - cut the text into ~1,500-character windows with 200 characters overlap,
            ignoring the law's structure. This is what most tutorials do.
  article - one chunk per article (and per annex). Very long articles are split
            at paragraph boundaries, and every piece starts with
            "Article N - Title" so the model always knows where it comes from.

Both return a list of dicts: {"text": ..., "articles": [...], ...metadata}.
"articles" is what we cite and what Ragas will check later.
"""
import re

WORDS = {
    "en": {"article": "Article", "annex": "ANNEX", "chapter": "CHAPTER", "section": "SECTION"},
    "de": {"article": "Artikel", "annex": "ANHANG", "chapter": "KAPITEL", "section": "ABSCHNITT"},
}

FIXED_SIZE = 1500     # characters, roughly 350-400 English tokens
FIXED_OVERLAP = 200   # characters shared between neighbouring chunks
ARTICLE_MAX = 4000    # characters; longer articles get split by paragraph


# ---------------------------------------------------------------- sections
def split_sections(text: str, lang: str) -> list[dict]:
    """Walk the Markdown line by line and cut it into articles and annexes.

    The chapter a line belongs to is remembered as metadata. Chapter/section
    headings themselves (and the title line after them) are not added to
    any article, so they don't pollute the article text.
    """
    w = WORDS[lang]
    head_re = re.compile(rf"^##\s+({w['article']}\s+\d+[a-z]?|{w['annex']}\s+[IVXLC]+[a-z]?)\s*$")
    struct_re = re.compile(rf"^#*\s*({w['chapter']}|{w['section']})\s+([IVXLC]+|\d+)\s*$")

    sections, current, chapter = [], None, None
    skip_next_title = False

    for line in text.splitlines():
        stripped = line.strip()

        m = head_re.match(stripped)
        if m:
            sid = m.group(1)
            current = {
                "id": sid,
                "kind": "annex" if sid.startswith(w["annex"]) else "article",
                "title": None,
                "chapter": chapter if not sid.startswith(w["annex"]) else None,
                "lines": [],
            }
            sections.append(current)
            continue

        # Chapter/section headings only exist between articles, never inside annexes.
        s = struct_re.match(stripped)
        if s and (current is None or current["kind"] == "article"):
            if s.group(1) == w["chapter"]:
                chapter = f"{s.group(1)} {s.group(2)}"
            skip_next_title = True
            continue
        if skip_next_title and stripped:
            skip_next_title = False      # the chapter/section title line
            continue

        if current is None:
            continue                     # preamble before Article 1
        if current["title"] is None and stripped:
            current["title"] = stripped.lstrip("#").strip()
            continue
        current["lines"].append(line)

    for sec in sections:
        sec["body"] = "\n".join(sec.pop("lines")).strip()
        sec["header"] = f"{sec['id']} - {sec['title']}"
    return sections


# ---------------------------------------------------------------- helpers
def _windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Character windows of ~size, cut at the last space so words stay whole."""
    spans, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        spans.append((start, end))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return spans


# ---------------------------------------------------------------- strategy A
def chunk_fixed(sections: list[dict]) -> list[dict]:
    parts, offsets, pos = [], [], 0
    for sec in sections:
        block = f"{sec['header']}\n{sec['body']}"
        parts.append(block)
        offsets.append((pos, pos + len(block), sec["id"]))
        pos += len(block) + 2
    full = "\n\n".join(parts)

    chunks = []
    for start, end in _windows(full, FIXED_SIZE, FIXED_OVERLAP):
        # Which articles does this window touch? Usually one, sometimes two.
        touched = [sid for (s, e, sid) in offsets if s < end and e > start]
        chunks.append({"text": full[start:end].strip(), "articles": touched, "strategy": "fixed"})
    return chunks


# ---------------------------------------------------------------- strategy B
def chunk_by_article(sections: list[dict]) -> list[dict]:
    chunks = []
    for sec in sections:
        pieces = _pack_paragraphs(sec["body"], ARTICLE_MAX - len(sec["header"]) - 20)
        for i, piece in enumerate(pieces, start=1):
            label = sec["header"] + (f" (part {i}/{len(pieces)})" if len(pieces) > 1 else "")
            chunks.append({
                "text": f"{label}\n\n{piece}",
                "articles": [sec["id"]],
                "article": sec["id"],
                "title": sec["title"],
                "chapter": sec["chapter"],
                "kind": sec["kind"],
                "part": i,
                "parts": len(pieces),
                "strategy": "article",
            })
    return chunks


def _pack_paragraphs(body: str, limit: int) -> list[str]:
    """Greedily group paragraphs into pieces of at most `limit` characters."""
    if len(body) <= limit:
        return [body]
    paragraphs = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces, buf = [], ""
    for p in paragraphs:
        if len(p) > limit:                       # one giant paragraph: hard-split it
            if buf:
                pieces.append(buf)
                buf = ""
            pieces += [p[s:e] for s, e in _windows(p, limit, 0)]
        elif len(buf) + len(p) + 2 > limit:
            pieces.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf:
        pieces.append(buf)
    return pieces
