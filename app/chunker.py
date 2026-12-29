import re

# split after . ! ? but not after "Fig."
SENT = re.compile(r"(?<=[.!?])(?<!Fig\.)\s+(?=[A-Z0-9(])")
HEAD = re.compile(r"^\d{1,2}\.\d(?:\.\d)?\s+[A-Z].{2,80}$")

def _words(items):
    return sum(len(s.split()) for s, _ in items)

def chunk_pages(pages, target=140, overlap=30):
    chunks, section = [], "Introduction"
    buf, new = [], 0  # (sentence, page) pairs; count not yet saved

    def save():
        nonlocal buf, new
        if new and _words(buf) >= 15:
            chunks.append({"id": f"c{len(chunks):03d}",
                           "text": " ".join(s for s, _ in buf),
                           "pages": sorted({p for _, p in buf}),
                           "section": section})
        tail = []
        for item in reversed(buf):
            if _words(tail) >= overlap or _words(tail + [item]) > 2 * overlap:
                break
            tail.insert(0, item)
        buf, new = tail, 0

    def add(lines, page):
        nonlocal new
        for sentence in SENT.split(" ".join(lines)):
            w = sentence.split()
            for i in range(0, len(w), target):  # splits very long sentences
                buf.append((" ".join(w[i:i + target]), page))
                new += 1
                if _words(buf) >= target:
                    save()

    for p in pages:
        para = []
        for line in p["text"].split("\n"):
            if HEAD.match(line):
                add(para, p["page"])
                save()
                para, buf, section = [], [], line
            else:
                para.append(line)
        add(para, p["page"])
    save()
    return chunks