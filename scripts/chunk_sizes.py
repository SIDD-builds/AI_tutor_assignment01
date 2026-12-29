import numpy as np
from app import extract, chunker, rag, llm

# (question, phrase from the chapter that answers it)
TESTS = [
 ("What is frequency?", "number of such oscillations"),
 ("What is amplitude?", "maximum disturbance"),
 ("Define pitch", "brain interprets"),
 ("What is the time period of a wave?", "time taken for one complete oscillation"),
 ("What decides how loud a sound is?", "by its amplitude"),
 ("What is ultrasound?", "higher than 20 khz"),
 ("How does a hearing aid work?", "battery operated"),
 ("How do doctors use ultrasound to see organs?", "images of internal organs"),
]

pages = extract.extract_pages("Sound.pdf")
for size in (80, 140, 250):
    chunks = chunker.chunk_pages(pages, target=size)
    vectors = rag.embed_chunks(chunks)
    hits, missed = 0, []
    for q, phrase in TESTS:
        sims = vectors @ llm.embed(["search_query: " + q])[0]
        top = " ".join(chunks[i]["text"] for i in np.argsort(-sims)[:4])
        if phrase in " ".join(top.lower().split()):
            hits += 1
        else:
            missed.append(q)
    print(f"size {size}: {len(chunks)} chunks, {hits}/{len(TESTS)} found, missed: {missed}")
