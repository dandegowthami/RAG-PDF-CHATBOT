import argparse
from pathlib import Path

from app.core.config import PDF_STORAGE_PATH
from app.services.chunk_service import create_chunks
from app.services.embedding_service import EmbeddingService
from app.services.pdf_service import extract_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an embedding smoke test on a PDF.")
    parser.add_argument(
        "pdf_path",
        nargs="?",
        type=Path,
        default=PDF_STORAGE_PATH / "Final_Year_Placement_Roadmap_Gowthami.pdf",
    )
    pdf_path = parser.parse_args().pdf_path
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    text = extract_text(pdf_path)
    chunks = create_chunks(text)
    if not chunks:
        raise ValueError(f"No text could be extracted from {pdf_path.name}.")

    embedding_service = EmbeddingService()
    embeddings = embedding_service.generate_embeddings(
        [chunk.page_content for chunk in chunks]
    )
    print(f"Total Chunks: {len(chunks)}")
    print(f"Embedding Shape: {embeddings.shape}")
    print("\nFirst Embedding:\n")
    print(embeddings[0])


if __name__ == "__main__":
    main()
