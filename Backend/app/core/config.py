import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

PDF_STORAGE_PATH = Path(
    os.getenv("PDF_STORAGE_PATH", str(BACKEND_DIR / "data" / "pdfs"))
).resolve()
VECTORSTORE_PATH = Path(
    os.getenv("CHROMA_PERSIST_DIRECTORY", str(BACKEND_DIR / "vectorstore"))
).resolve()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))
MAX_RETRIEVAL_RETRIES = 2
MAX_PDF_SIZE_BYTES = 50 * 1024 * 1024
