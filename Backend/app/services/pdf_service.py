from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf_documents(
    pdf_path: str | Path,
    document_id: str,
    filename: str,
) -> list[Document]:
    pages = PyPDFLoader(str(pdf_path)).load()
    documents: list[Document] = []

    for page in pages:
        page_number = int(page.metadata.get("page", 0)) + 1
        documents.append(
            Document(
                page_content=page.page_content,
                metadata={
                    "document_id": document_id,
                    "pdf_name": filename,
                    "source": filename,
                    "page": page_number,
                    "page_number": page_number,
                },
            )
        )

    return documents


def extract_text(pdf_path: str | Path) -> str:
    return "\n".join(
        document.page_content
        for document in PyPDFLoader(str(pdf_path)).load()
        if document.page_content
    )
