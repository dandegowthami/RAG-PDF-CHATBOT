from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.pdf_routes import router
from app.core.config import PDF_STORAGE_PATH
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.services.vector_service import VectorService

app = FastAPI(title="Multi-PDF RAG Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embedding_service = EmbeddingService()
vector_service = VectorService(embedding_service)
llm_service = LLMService()
rag_service = RAGService(vector_service, llm_service)
app.state.embedding_service = embedding_service
app.state.vector_service = vector_service
app.state.llm_service = llm_service
app.state.rag_service = rag_service
app.state.pdf_storage_path = PDF_STORAGE_PATH


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Multi PDF RAG Chatbot Backend Running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(router)
