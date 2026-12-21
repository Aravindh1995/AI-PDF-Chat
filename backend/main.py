import logging
import os
import time
from pathlib import Path

import chromadb
import pymupdf as fitz
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types

load_dotenv(Path(__file__).resolve().parent / ".env")
logger = logging.getLogger(__name__)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pdf_chunks_v2",
    metadata={"hnsw:space": "cosine"}
)
models = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=api_key)

def embed_texts(texts, task_type):
    client = get_client()
    embeddings = []
    batch_size = 25
    for i in range(0, len(texts), batch_size):
        if i > 0:
            time.sleep(16)
        batch = texts[i:i + batch_size]
        result = None
        for attempt in range(3):
            try:
                result = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=768,
                    ),
                )
                break
            except Exception as exc:
                if "429" in str(exc) and attempt < 2:
                    print("Embedding quota hit, waiting 40s...")
                    time.sleep(40)
                else:
                    raise
        if result is None or result.embeddings is None:
            raise RuntimeError("Embedding response did not contain embeddings.")
        embeddings.extend([e.values for e in result.embeddings])
        print(f"Embedded {len(embeddings)}/{len(texts)} chunks")
    return embeddings

@app.get('/')
def home():
    return {'message': 'AI PDF chat pdf working'}

@app.delete('/clear')
def clear_all():
    global collection
    try:
        chroma_client.delete_collection("pdf_chunks_v2")
    except Exception:
        pass
    collection = chroma_client.get_or_create_collection(
        name="pdf_chunks_v2", metadata={"hnsw:space": "cosine"})
    return {"message": "Cleared all PDFs"}

@app.post('/upload-pdf')
async def upload_pdf(file: UploadFile):
    pdf_bytes = await file.read()
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.") from exc
    with doc:
        page_count = len(doc)
        page_texts: list[str] = [str(p.get_text("text")) for p in doc]
        full_text = "".join(page_texts)
    if not full_text.strip():
        raise HTTPException(status_code=422, detail="The PDF contains no extractable text.")
    pdf_chunks = []
    for page_number, text in enumerate(page_texts, start=1):
        for i in range(0, len(text), 800):
            chunk = text[i:i + 1000]
            if chunk.strip():
                pdf_chunks.append({"text": chunk, "page": page_number})
    start = time.time()
    embeddings = embed_texts([c["text"] for c in pdf_chunks], "RETRIEVAL_DOCUMENT")
    collection.add(
        ids=[f"{file.filename}_{i}" for i in range(len(pdf_chunks))],
        embeddings=embeddings,
        documents=[c["text"] for c in pdf_chunks],
        metadatas=[{"page": c["page"], "file": file.filename} for c in pdf_chunks]
    )
    print(f"Embed+Chroma time: {time.time() - start:.1f}s for {len(pdf_chunks)} chunks")
    return {"fileName": file.filename, "pages": page_count,
            "characters": len(full_text), "total_chunks": len(pdf_chunks),
            "preview": full_text[:300]}

@app.get('/ask')
def ask_question(input: str, prev: str = ""):
    if collection.count() == 0:
        return {"error": "Upload PDF first"}
    search_text = f"{prev} {input}" if prev else input
    question_embedding = embed_texts([search_text], "RETRIEVAL_QUERY")[0]
    results = collection.query(query_embeddings=[question_embedding], n_results=10)
    top_chunks, sources, seen_pages = [], [], set()
    documents = (results.get("documents") or [[]])[0] or []
    metadatas = (results.get("metadatas") or [[]])[0] or []
    distances = (results.get("distances") or [[]])[0] or []
    for doc, meta, distance in zip(documents, metadatas, distances):
        if doc is None or meta is None:
            continue
        key = (meta.get("file", ""), meta["page"])
        if key in seen_pages:
            continue
        seen_pages.add(key)
        top_chunks.append(doc)
        sources.append({"file": meta.get("file", ""), "page": meta["page"],
                        "score": round(1 - distance, 3), "text": doc[:300]})
        if len(top_chunks) == 5:
            break
    if not sources or sources[0]["score"] < 0.35:
        return {"question": input, "answer": "Not found in PDF.", "sources": sources}
    context = "\n\n".join(top_chunks)
    prompt = f"""Answer using the context below.
    If the context contains a multiple choice question with options, select the correct option(s) from the options given in the context and explain briefly why.
    If the context mentions the topic, explain what it says about it, even if there is no direct definition.
    Only say: Not found in PDF. if the context is completely unrelated to the question.
    Context: {context}
    Previous question: {prev}
    Question: {input}
    Answer: """
    client = get_client()
    response, last_error = None, None
    for model in models:
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            break
        except Exception as exc:
            last_error = exc
            logger.warning("Gemini model %s failed: %s", model, exc)
    if response is None:
        raise HTTPException(status_code=502, detail=f"Gemini API failed: {last_error}")
    if not response.text:
        raise HTTPException(status_code=502, detail="The AI service returned an empty response.")
    return {"question": input, "answer": response.text, "sources": sources}

@app.get('/files')
def list_files():
    data = collection.get(include=["metadatas"])
    files = {}
    for meta in data["metadatas"] or []:
        name = meta.get("file", "unknown")
        files[name] = files.get(name, 0) + 1
    return {"files": [{"file": k, "chunks": v} for k, v in files.items()]}

@app.delete('/files/{filename}')
def delete_file(filename: str):
    collection.delete(where={"file": filename})
    return {"message": f"Deleted {filename}"}
