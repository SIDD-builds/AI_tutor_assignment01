import json
from . import config as C, llm

def load_images():
    with open("data/images.json") as f:
        return json.load(f)

def build_index(items):
    return llm.embed([
        f"search_document: {i['title']}. {', '.join(i['keywords'])}. {i['description']}"
        for i in items])

def pick_image(question, answer, items, vectors, grounded=True):
    if not grounded:
        return None
    q, a = llm.embed(["search_query: " + question,
                      "search_query: " + answer[:500]])
    scores = 0.6 * (vectors @ q) + 0.4 * (vectors @ a)
    best = int(scores.argmax())
    if scores[best] < C.IMG_MIN_SIM:
        return None
    return {**items[best], "score": round(float(scores[best]), 3),
            "url": f"/static/images/{items[best]['filename']}"}
