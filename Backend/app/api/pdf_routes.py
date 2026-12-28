import logging
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pypdf.errors import PdfReadError
from starlette.concurrency import run_in_threadpool

from app.core.config import MAX_PDF_SIZE_BYTES, PDF_STORAGE_PATH
from app.models.question import QuestionRequest
from app.services.chunk_service import create_chunks
from app.services.pdf_service import load_pdf_documents
from app.services.vector_service import VectorService

logger = logging.getLogger(__name__)
router = APIRouter()


def _storage_path(request: Request) -> Path:
    return Path(getattr(request.app.state, "pdf_storage_path", PDF_STORAGE_PATH))


def _remove_pdf_file(pdf_path: Path) -> None:
    try:
        pdf_path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Failed to remove uploaded PDF file %s", pdf_path)


def _index_pdf(
    pdf_path: Path,
    document_id: str,
    filename: str,
    vector_service: VectorService,
) -> dict[str, Any]:
    documents = load_pdf_documents(pdf_path, document_id, filename)
    text = "\n".join(document.page_content for document in documents)
    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="No extractable text was found in the uploaded PDF.",
        )

    chunks = create_chunks(documents)
    embedding_dimension = vector_service.embedding_service.embedding_dimension
    stored_chunks = vector_service.add_documents(chunks)
    return {
        "document_id": document_id,
        "filename": filename,
        "characters": len(text),
        "total_chunks": len(chunks),
        "stored_chunks": stored_chunks,
        "embedding_dimension": embedding_dimension,
        "status": "PDF Processed Successfully",
    }


async def _process_upload(file: UploadFile, request: Request) -> dict[str, Any]:
    original_filename = Path(file.filename or "").name
    if not original_filename or Path(original_filename).suffix.lower() != ".pdf":
        await file.close()
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    try:
        content = await file.read(MAX_PDF_SIZE_BYTES + 1)
    except Exception as exc:
        await file.close()
        logger.exception("Failed to read uploaded PDF %s", original_filename)
        raise HTTPException(status_code=400, detail="Unable to read the uploaded file.") from exc
    if not content:
        await file.close()
        raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
    if len(content) > MAX_PDF_SIZE_BYTES:
        await file.close()
        raise HTTPException(status_code=413, detail="PDF files must be 50 MB or smaller.")
    if b"%PDF-" not in content[:1024]:
        await file.close()
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    document_id = str(uuid4())
    storage_path = _storage_path(request)
    pdf_path = storage_path / f"{document_id}.pdf"

    try:
        storage_path.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(content)
        return await run_in_threadpool(
            _index_pdf,
            pdf_path,
            document_id,
            original_filename,
            request.app.state.vector_service,
        )
    except HTTPException:
        _remove_pdf_file(pdf_path)
        raise
    except (PdfReadError, ValueError) as exc:
        _remove_pdf_file(pdf_path)
        raise HTTPException(
            status_code=422,
            detail=f"Unable to read the uploaded PDF: {exc}",
        ) from exc
    except Exception as exc:
        _remove_pdf_file(pdf_path)
        logger.exception("Failed to process uploaded PDF %s", original_filename)
        raise HTTPException(
            status_code=500,
            detail="The PDF could not be processed. Check the server logs for details.",
        ) from exc
    finally:
        await file.close()


@router.post("/upload")
async def upload_pdf(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    return await _process_upload(file, request)


@router.post("/upload/multiple")
async def upload_multiple_pdfs(
    request: Request,
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    results = []
    for file in files:
        try:
            results.append(await _process_upload(file, request))
        except HTTPException as exc:
            results.append(
                {
                    "filename": Path(file.filename or "").name,
                    "status": "failed",
                    "error": exc.detail,
                }
            )

    successful = sum(result.get("status") == "PDF Processed Successfully" for result in results)
    return {
        "results": results,
        "successful": successful,
        "failed": len(results) - successful,
    }


@router.get("/stats")
def get_stats(request: Request) -> dict[str, int]:
    vector_service = request.app.state.vector_service
    return {
        "total_chunks": vector_service.get_total_chunks(),
        "total_documents": len(vector_service.get_document_records()),
    }


@router.get("/documents")
def get_documents(request: Request) -> dict[str, list[Any]]:
    vector_service = request.app.state.vector_service
    records = vector_service.get_document_records()
    return {
        "documents": vector_service.get_all_documents(),
        "document_records": records,
    }


@router.delete("/clear")
def clear_database(request: Request) -> dict[str, str]:
    request.app.state.vector_service.clear_database()
    storage_path = _storage_path(request)
    if storage_path.exists():
        try:
            for pdf_path in storage_path.glob("*.pdf"):
                pdf_path.unlink()
        except OSError as exc:
            logger.exception("Failed to remove uploaded PDF files")
            raise HTTPException(
                status_code=500,
                detail="The vector database was cleared, but PDF cleanup failed.",
            ) from exc
    return {"message": "Database and PDFs cleared successfully"}


@router.delete("/documents/{document_id}")
def delete_document_by_id(
    document_id: UUID,
    request: Request,
) -> dict[str, Any]:
    document_id_text = str(document_id)
    deleted_chunks = request.app.state.vector_service.delete_document(document_id_text)
    if not deleted_chunks:
        raise HTTPException(status_code=404, detail="Document not found.")
    pdf_path = _storage_path(request) / f"{document_id_text}.pdf"
    pdf_path.unlink(missing_ok=True)
    return {
        "message": "Document deleted successfully",
        "document": document_id_text,
        "deleted_chunks": deleted_chunks,
    }


@router.delete("/document/{pdf_name}")
def delete_document_by_name(pdf_name: str, request: Request) -> dict[str, Any]:
    safe_filename = Path(pdf_name).name
    vector_service = request.app.state.vector_service
    records = [
        record
        for record in vector_service.get_document_records()
        if record["pdf_name"] == safe_filename
    ]
    deleted_chunks = vector_service.delete_document_by_filename(safe_filename)

    storage_path = _storage_path(request)
    for record in records:
        document_id = record["document_id"]
        if not document_id.startswith("legacy:"):
            (storage_path / f"{document_id}.pdf").unlink(missing_ok=True)
    legacy_pdf_path = storage_path / safe_filename
    if legacy_pdf_path.parent.resolve() == storage_path.resolve():
        legacy_pdf_path.unlink(missing_ok=True)

    return {
        "message": "Document deleted successfully",
        "document": safe_filename,
        "deleted_chunks": deleted_chunks,
    }


@router.post("/ask")
def ask_question(request: Request, payload: QuestionRequest) -> dict[str, Any]:
    try:
        state = request.app.state.rag_service.answer(payload.question)
    except Exception as exc:
        logger.exception("RAG question answering failed")
        raise HTTPException(
            status_code=502,
            detail={
                "message": "The question could not be answered.",
                "error": str(exc),
            },
        ) from exc

    source_documents = state.get("sources", [])
    page_map: dict[str, set[int]] = {}
    source_names = []
    for source in source_documents:
        filename = str(source["filename"])
        if filename not in source_names:
            source_names.append(filename)
        page_number = source.get("page_number")
        if page_number is not None:
            page_map.setdefault(filename, set()).add(int(page_number))

    return {
        "question": payload.question,
        "answer": state.get("answer", ""),
        "sources": source_names,
        "source_documents": source_documents,
        "pages": [
            {"filename": filename, "page_numbers": sorted(page_numbers)}
            for filename, page_numbers in page_map.items()
        ],
        "error": state.get("error"),
    }
