from pathlib import Path
from typing import Any
import uuid

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.core.config import RETRIEVAL_K, VECTORSTORE_PATH
from app.services.embedding_service import EmbeddingService


class VectorService:
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        persist_directory: str | Path = VECTORSTORE_PATH,
    ) -> None:
        self.embedding_service = embedding_service or EmbeddingService()
        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(
            name="pdf_documents"
        )
        self.vector_store = Chroma(
            client=self.client,
            collection_name="pdf_documents",
            embedding_function=self.embedding_service.embeddings,
        )

    def add_documents(self, documents: list[Document]) -> int:
        ids: list[str] = []
        stored_documents: list[Document] = []

        for index, document in enumerate(documents):
            metadata = dict(document.metadata)
            metadata.setdefault("chunk_id", index)
            document_id = str(metadata.get("document_id") or uuid.uuid4())
            metadata["document_id"] = document_id
            ids.append(f"{document_id}_{metadata['chunk_id']}")
            stored_documents.append(
                Document(page_content=document.page_content, metadata=metadata)
            )

        if not stored_documents:
            return 0

        self.vector_store.add_documents(stored_documents, ids=ids)
        return len(stored_documents)

    def get_retriever(
        self,
        top_k: int = RETRIEVAL_K,
        metadata_filter: dict[str, Any] | None = None,
    ) -> BaseRetriever:
        if top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        search_kwargs: dict[str, Any] = {"k": top_k}
        if metadata_filter:
            search_kwargs["filter"] = metadata_filter
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )

    def get_total_chunks(self) -> int:
        return self.collection.count()

    def get_document_records(self) -> list[dict[str, Any]]:
        results = self.collection.get(include=["metadatas"])
        records: dict[str, dict[str, Any]] = {}

        for metadata in results["metadatas"] or []:
            if not metadata:
                continue
            filename = str(metadata.get("pdf_name") or metadata.get("source") or "")
            if not filename:
                continue
            document_id = str(metadata.get("document_id") or f"legacy:{filename}")
            record = records.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "pdf_name": filename,
                    "chunk_count": 0,
                },
            )
            record["chunk_count"] += 1

        return sorted(
            records.values(),
            key=lambda record: (record["pdf_name"].casefold(), record["document_id"]),
        )

    def get_all_documents(self) -> list[str]:
        return sorted(
            {record["pdf_name"] for record in self.get_document_records()},
            key=str.casefold,
        )

    def delete_document(self, document_id: str) -> int:
        results = self.collection.get(where={"document_id": document_id})
        ids_to_delete = results["ids"]

        if not ids_to_delete and document_id.startswith("legacy:"):
            return self.delete_document_by_filename(document_id.removeprefix("legacy:"))

        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def delete_document_by_filename(self, pdf_name: str) -> int:
        results = self.collection.get(where={"pdf_name": pdf_name})
        ids_to_delete = results["ids"]
        if ids_to_delete:
            self.collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)

    def clear_database(self) -> bool:
        all_data = self.collection.get(include=["metadatas"])
        ids = all_data["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return True

    def search_documents(
        self,
        query_embedding: list[float],
        top_k: int = RETRIEVAL_K,
    ) -> dict[str, Any]:
        total_chunks = self.collection.count()
        if total_chunks == 0:
            return {
                "documents": [[]],
                "metadatas": [[]],
                "ids": [[]],
                "distances": [[]],
            }
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=max(1, min(top_k, total_chunks)),
        )
