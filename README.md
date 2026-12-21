# AI PDF Chat

Chat with your PDF using RAG. Upload a PDF, ask questions, get answers only from the document with page sources.

**Live Demo:** https://ai-pdf-chat-rosy.vercel.app
**Backend API:** https://ai-pdf-chat-f0q6.onrender.com

<img width="1347" height="600" alt="image" src="https://github.com/user-attachments/assets/4cc32c88-ea4d-44f4-82b5-0d00203fcb36" />

## Tech Stack
- Frontend: Angular, TypeScript, deployed on Vercel
- Backend: Python, FastAPI, deployed on Render
- AI: Google Gemini for answers and embeddings
- Vector DB: ChromaDB
- PDF Parsing: PyMuPDF

## How It Works
1. User uploads a PDF
2. Backend extracts text and splits it into chunks
3. Gemini creates embeddings for each chunk, stored in ChromaDB
4. Question is embedded and matched against chunks
5. Top chunks are sent to Gemini, which answers with sources

## Run Locally
Backend:
\`\`\`bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
\`\`\`

Frontend:
\`\`\`bash
cd frontend
npm install
ng serve
\`\`\`
