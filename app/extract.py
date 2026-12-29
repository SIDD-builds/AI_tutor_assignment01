import re
import pymupdf

# running headers, footers and bare page numbers
NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|\d{1,3})$", re.I)

def _clean(text: str) -> str:
    """Drop noise and repeated lines, and repair one broken formula."""
    out = []
    for line in (l.strip() for l in text.splitlines()):
        if not line or NOISE.match(line):
            continue
        if out and line == out[-1]:
            continue
        # "Fig. 11.7:" followed by the full caption: keep only the caption
        if out and out[-1].startswith("Fig.") and line.startswith(out[-1]):
            out[-1] = line
            continue
        out.append(line)
    return re.sub(r"= 1\n[vn]\nT\b", "frequency = 1 / time period", "\n".join(out))

def extract_pages(pdf_path: str) -> list[dict]:
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")

    pages = []
    for number, page in enumerate(doc, start=1):
        mid = page.rect.width / 2
        blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text only
        # left column first, then right; top to bottom in each
        blocks.sort(key=lambda b: (0 if b[0] < mid - 20 else 1, round(b[1]), b[0]))
        text = _clean("\n".join(b[4] for b in blocks))
        if text:
            pages.append({"page": number, "text": text})

    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No extractable text (scanned PDF?)")
    return pages