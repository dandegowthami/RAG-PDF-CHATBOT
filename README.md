# Multi-PDF RAG Chatbot

A React/Vite frontend and FastAPI backend for asking grounded questions about uploaded PDFs. The project keeps its Sentence Transformers embedding model, persistent Chroma database, and Groq-hosted Llama model while using LangChain for document processing and retrieval and LangGraph to orchestrate question answering.

## Architecture

```text
React + Vite + Axios
        │
        ├── PDF upload, list, delete, clear
        └── POST /ask
                │
             FastAPI
                │
     ┌──────────┴────────────┐
     │                       │
PyPDFLoader             Compiled LangGraph
     │                 retrieve → relevance
LangChain Documents       ├─ relevant → answer
     │                     └─ retry → rewrite
RecursiveCharacterTextSplitter                 │
     │                                       no context
HuggingFaceEmbeddings                           │
     │                                          END
LangChain Chroma ── retrieved context ── ChatGroq
     │
Persistent Chroma collection
```

### Existing functionality preserved

- React, Vite, Axios, and the existing chat/upload components and CSS.
- FastAPI endpoints used by the existing frontend: `/upload`, `/documents`, `/document/{pdf_name}`, `/clear`, and `/ask`.
- PyPDF-based extraction, the `all-MiniLM-L6-v2` Sentence Transformers model, the `pdf_documents` Chroma collection, and the configured Groq Llama model.

### LangChain and LangGraph integration

- `PyPDFLoader` produces page-level LangChain `Document`s with the original filename, document ID, and 1-based page number. Existing PDF files remain stored under `Backend/data/pdfs` by default.
- Upload validation accepts `.pdf` files up to 50 MB, checks the PDF header, and reports files with no extractable text.
- `RecursiveCharacterTextSplitter` creates 1000-character chunks with 200-character overlap and preserves document/page metadata.
- One `HuggingFaceEmbeddings` instance is shared by ingestion and the LangChain Chroma retriever. The vector store wraps the existing persistent `pdf_documents` collection; it does not create a second database. New chunks are embedded once when added.
- `ChatGroq`, `ChatPromptTemplate`, `StrOutputParser`, and LangChain runnable chains handle relevance evaluation, query rewriting, and grounded answer generation.
- The chat service compiles a LangGraph `StateGraph` and the `/ask` endpoint invokes it. Irrelevant retrieval can trigger at most two query rewrites; the graph then returns a no-context answer rather than asking the LLM to guess.
- Responses keep the legacy `sources` filename list and add per-chunk filenames, page numbers, excerpts, and an `error` field.

The linked multimodal RAG project is used as an architectural reference for separating API, processing, and UI responsibilities. This project intentionally does **not** copy its CLIP/image pipeline, FAISS store, cache, or guardrails: those would replace or expand the explicitly retained stack and are not required for this upgrade.

## Technology

| Layer | Technology |
|---|---|
| Frontend | React, Vite, Axios, existing CSS |
| API | Python, FastAPI, Uvicorn |
| PDF processing | PyPDF through LangChain `PyPDFLoader` |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | Sentence Transformers `all-MiniLM-L6-v2` via `HuggingFaceEmbeddings` |
| Vector storage | Persistent ChromaDB via LangChain Chroma |
| LLM | Groq `ChatGroq` (default: `llama-3.3-70b-versatile`) |
| Orchestration | LangGraph `StateGraph` |

## Setup and execution

### Backend

From the repository root, create and activate a virtual environment, then install the backend dependencies:

```powershell
cd Backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create `Backend/.env` and set your Groq key:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.3-70b-versatile
```

Optional settings:

```env
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_DEVICE=cpu
CHROMA_PERSIST_DIRECTORY=./vectorstore
PDF_STORAGE_PATH=./data/pdfs
RETRIEVAL_K=5
```

Run the API from the `Backend` directory:

```powershell
uvicorn main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive API documentation is at `http://127.0.0.1:8000/docs`. The embedding model is loaded by the backend, and its initial load may download model files if they are not cached.

### Frontend

In another terminal:

```powershell
cd Frontend
npm install
npm run dev
```

The development frontend uses `http://127.0.0.1:8000` by default. To use a different backend, set `VITE_API_URL` in the frontend environment, for example `VITE_API_URL=http://localhost:8000`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Backend welcome response |
| GET | `/health` | Health check |
| GET | `/stats` | Stored chunk and document counts |
| POST | `/upload` | Upload one PDF using multipart field `file` |
| POST | `/upload/multiple` | Upload multiple PDFs using repeated multipart field `files` |
| GET | `/documents` | List legacy filename values and document records |
| DELETE | `/documents/{document_id}` | Delete one document by ID |
| DELETE | `/document/{pdf_name}` | Backward-compatible deletion by filename |
| DELETE | `/clear` | Clear the collection and uploaded PDF files |
| POST | `/ask` | Run the compiled LangGraph RAG workflow |

Example question request:

```json
{
  "question": "What does the report say about the project timeline?"
}
```

The response includes `answer`, the backward-compatible `sources` filename list, `source_documents` (filename, page number, and excerpt), grouped `pages`, and `error`. Questions must contain non-whitespace text and be no longer than 4000 characters.

## Tests

Backend tests use deterministic fake embeddings and fake LLM runnables, so they exercise Chroma persistence, retrieval, query rewriting, retry limits, source attribution, upload validation, and document deletion without making Groq API calls:

```powershell
cd Backend
python -m unittest discover -s tests -v
```

Frontend checks:

```powershell
cd Frontend
npm run lint
npm run build
```

For a live end-to-end question, set a valid `GROQ_API_KEY`, start both services, upload one or more PDFs, and ask a question in the React chat.
