from app import extract, chunker, rag

chunks = chunker.chunk_pages(extract.extract_pages("Sound.pdf"))
vectors = rag.embed_chunks(chunks)

for q in ["How is sound produced?", "What is an echo?",
          "Who won the cricket world cup?"]:
    r = rag.answer(q, chunks, vectors)
    print(f"\nQ: {q}\nscore: {r['top_score']:.2f}\nA: {r['answer']}")
    