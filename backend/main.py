from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import os
from pathlib import Path
import pymupdf as fitz
from google import genai
from dotenv import load_dotenv
model = "gemini-3.8-flash"


load_dotenv(Path(__file__).resolve().parent / ".env")
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set")


app = FastAPI()
pdf_chunks = []

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*']
)

@app.get('/')
def home():
    return {'message' :'AI PDF chat pdf working'}

@app.post('/upload-pdf')
async def upload_pdf(file: UploadFile):
    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    full_text = ''
    for page in doc:
        full_text += str(page.get_text())

    # doc.close()

    global pdf_chunks
    pdf_chunks = []
    chunk_size = 1000
    overlap = 200

    for i in range(0, len(full_text), chunk_size - overlap):
        chunk = full_text[i:i + chunk_size]
        pdf_chunks.append(chunk)

    return{
        "fileName" : file.filename,
        "pages" : len(doc),
        "characters" : len(full_text),
        "total_chunks" : len(pdf_chunks),
        "preview" : full_text[0][:300] if pdf_chunks else ""
    }

@app.get('/search')
def search_chunks(q: str):
    if not pdf_chunks:
        return { "mesage" : "Upload PDF first" }

    words = q.lower().split()
    scored = []

    for index, chunk in enumerate(pdf_chunks):
        score = 0
        lower_chunk = chunk.lower()
        for word in words:
            if word in lower_chunk:
                score += lower_chunk.count(word)
        if score > 0:
            scored.append({'chunk_index': index, "score": score, "text": chunk[:500]})

    scored.sort(key= lambda x: x["score"], reverse=True)

    return {
        "question" : q,
        "top_results" : scored[:3]
    }

@app.get('/ask')
def ask_question(input : str):
    if not pdf_chunks:
        return { "error" : "Upload PDF first" }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured. Set it in the backend environment.",
        )

    words = [w for w in input.lower().split() if w not in ['what', 'is', 'the', 'a', 'an', 'of'] ]
    scored = []

    for index, chunk in enumerate(pdf_chunks):
        score = sum(chunk.lower().count(word) for word in words)
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key= lambda x: x[0], reverse=True)
    top_chunks = [chunk for score, chunk in scored[:3]]
    context = "\n\n".join(top_chunks)

    prompt = f"""Answers only using the context below. If answer is not in the content, say :Not found in PDF.
    Keep answer short and simple.
    Context: { context }
    Question: { input }
    Answer: """

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    return { "question" : input, "answer" : response.text }