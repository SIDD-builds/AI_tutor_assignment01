import tempfile, uuid, os
import httpx
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from . import config as C, extract, chunker, store, rag, images

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory="static"), name="static")
ITEMS = images.load_images()
OLLAMA_DOWN = "The AI model is not responding. Is Ollama running?"

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    data = file.file.read()
    if len(data) > C.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, "PDF is too large")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        t.write(data)
    try:
        chunks = chunker.chunk_pages(extract.extract_pages(t.name))
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(t.name)
    if not chunks:
        raise HTTPException(422, "No usable text found")
    try:
        vectors = rag.embed_chunks(chunks)
    except httpx.HTTPError:
        raise HTTPException(503, OLLAMA_DOWN)
    topic_id = uuid.uuid4().hex[:12]
    store.save(topic_id, chunks, vectors)
    return {"topicId": topic_id, "chunks": len(chunks)}

class ChatIn(BaseModel):
    topicId: str
    question: str = Field(min_length=2, max_length=500)

def get_topic(topic_id):
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId, upload a PDF first")
    return topic

@app.post("/chat")
def chat(body: ChatIn):
    chunks, vectors = get_topic(body.topicId)
    q = body.question.strip()
    if len(q) < 2:
        raise HTTPException(422, "Question is empty")
    try:
        res = rag.answer(q, chunks, vectors)
        image = None
        if res["grounded"]:
            image = images.pick_image(q, res["answer"], ITEMS, images.build_index(ITEMS))
    except httpx.HTTPError:
        raise HTTPException(503, OLLAMA_DOWN)
    return {"answer": res["answer"], "image": image, "sources": res["sources"]}

@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    get_topic(topic_id)
    return [{**i, "url": f"/static/images/{i['filename']}"} for i in ITEMS]
