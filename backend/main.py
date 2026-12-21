import logging
import os
from pathlib import Path

import numpy as np
import pymupdf as fitz
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from sentence_transformers import SentenceTransformer
import chromadb
import time

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(
    name="pdf_chunks",
    metadata={"hnsw:space": "cosine"}
)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
pdf_embeddings = None
# "gemini-4-hydrogen", "gemma-4-31b-it", "gemma-4-26b-a4b-it"
models = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

logger = logging.getLogger(__name__)

load_dotenv(Path(__file__).resolve().parent / ".env")

app = FastAPI()
pdf_chunks = []

@app.get('/')
def home():
    return {'message' :'AI PDF chat pdf working'}

@app.delete('/clear')
def clear_all():
    global collection
    try:
        chroma_client.delete_collection("pdf_chunks")
    except Exception:
        pass
    collection = chroma_client.get_or_create_collection(
        name="pdf_chunks",
        metadata={"hnsw:space": "cosine"}
    )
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
        page_texts = []
        for page in doc:
            text = page.get_text("text")
            if isinstance(text, str):
                page_texts.append(text)
        full_text = "".join(page_texts)

    if not full_text.strip():
        raise HTTPException(status_code=422, detail="The PDF contains no extractable text.")

    global pdf_chunks, collection
    pdf_chunks = []
    chunk_size = 1000
    overlap = 200

    for page_number, text in enumerate(page_texts, start=1):
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size]
            if chunk.strip():
                pdf_chunks.append({"text": chunk, "page": page_number})

    start = time.time()
    embeddings = embedding_model.encode(
    [c["text"] for c in pdf_chunks],
    batch_size=32,
    show_progress_bar=False
    )

    collection.add(
        ids=[f"{file.filename}_{i}" for i in range(len(pdf_chunks))],
        embeddings=embeddings.tolist(),
        documents=[c["text"] for c in pdf_chunks],
        metadatas=[{"page": c["page"], "file": file.filename} for c in pdf_chunks]
    )
    print(f"Encode+Chroma time: {time.time() - start:.1f}s for {len(pdf_chunks)} chunks")
    return{
        "fileName" : file.filename,
        "pages" : page_count,
        "characters" : len(full_text),
        "total_chunks" : len(pdf_chunks),
        "preview" : full_text[:300]
    }

@app.get('/ask')
def ask_question(input : str, prev: str = ""):
    if collection.count() == 0:
        return { "error" : "Upload PDF first" }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured. Set it in the backend environment.",
        )

    search_text = f"{prev} {input}" if prev else input
    question_embedding = embedding_model.encode([search_text])[0]
    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=10
    )

    top_chunks = []
    sources = []
    seen_pages = set()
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
        sources.append({
            "file": meta.get("file", ""),
            "page": meta["page"],
            "score": round(1 - distance, 3),
            "text": doc[:300]
        })
        if len(top_chunks) == 5:
            break

    context = "\n\n".join(top_chunks)

    if not sources or sources[0]["score"] < 0.35:
        return {
            "question": input,
            "answer": "Not found in PDF.",
            "sources": sources
        }

    prompt = f"""Answer using only the context below. Summarize and combine information from different parts of the context. If the context mentions the topic, explain what it says about it, even if there is no direct definition.
    Only say: Not found in PDF. if the context is completely unrelated to the question.
    Context: {context}
    Previous question: {prev}
    Question: {input}
    Answer: """

    

    client = genai.Client(api_key=api_key)
    last_error = None

    for model in models:
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            break
        except genai.errors.APIError as exc:
            last_error = exc
            logger.warning("Gemini model %s failed with status %s; trying the next model", model, exc.code)
        except Exception as exc:
            last_error = exc
            logger.warning("Gemini model %s failed unexpectedly; trying the next model", model)

    else:
        api_error = last_error
        if isinstance(api_error, genai.errors.APIError):
            error_code = getattr(api_error, "code", None)
            error_message = getattr(api_error, "message", None)
            raise HTTPException(
                status_code=503 if error_code in (429, 503) else 502,
                detail=f"Gemini API request failed ({error_code or 'unknown'}): {error_message or 'See backend logs.'}",
            ) from api_error

        logger.exception("Unexpected error while requesting a Gemini response")
        raise HTTPException(
            status_code=502,
            detail="Unexpected error while requesting AI response. See backend logs.",
        ) from last_error

    if not response.text:
        logger.error("Gemini API returned an empty response")
        raise HTTPException(status_code=502, detail="The AI service returned an empty response.")
    return { "question": input, "answer": response.text, "sources": sources }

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

app = CORSMiddleware(
    app=app,
    allow_origins=["http://localhost:4200", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)