from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.api.pdf_routes import router
from app.services.chunk_service import create_chunks
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.pdf_service import load_pdf_documents
from app.services.rag_service import RAGService
from app.services.vector_service import VectorService


def create_pdf(page_texts: list[str]) -> bytes:
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        stream = DecodedStreamObject()
        escaped_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(
            f"BT /F1 12 Tf 72 720 Td ({escaped_text}) Tj ET".encode("latin-1")
        )
        page[NameObject("/Contents")] = writer._add_object(stream)

    output = BytesIO()
    writer.write(output)
    return output.getvalue()


class FakeEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.client = SimpleNamespace(get_sentence_embedding_dimension=lambda: 3)
        self.document_batches: list[list[str]] = []
        self.queries: list[str] = []

    @staticmethod
    def _vector(text: str) -> list[float]:
        normalized = text.casefold()
        return [
            float("alpha" in normalized),
            float("beta" in normalized),
            1.0,
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_batches.append(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vector(text)


class QueueRetriever:
    def __init__(self, retrieve):
        self.retrieve = retrieve
        self.queries: list[str] = []

    def invoke(self, query: str) -> list[Document]:
        self.queries.append(query)
        return self.retrieve(query)


class RAGGraphTests(unittest.TestCase):
    def create_service(
        self,
        retriever: QueueRetriever,
        evaluator,
        rewrite,
        answer,
        max_retries: int = 2,
    ) -> RAGService:
        vector_service = SimpleNamespace(get_retriever=lambda: retriever)
        return RAGService(
            vector_service=vector_service,
            llm_service=LLMService(),
            max_retries=max_retries,
            relevance_evaluator=RunnableLambda(evaluator),
            rewrite_chain=RunnableLambda(rewrite),
            answer_chain=RunnableLambda(answer),
        )

    def test_graph_rewrites_query_then_returns_cited_answer(self) -> None:
        retriever = QueueRetriever(
            lambda query: [
                Document(
                    page_content=(
                        "The alpha project was completed in 2024."
                        if query == "improved query"
                        else "Information about unrelated beta topics."
                    ),
                    metadata={
                        "document_id": "doc-1",
                        "pdf_name": "report.pdf",
                        "page_number": 3,
                        "chunk_id": 0,
                    },
                )
            ]
        )
        service = self.create_service(
            retriever,
            evaluator=lambda values: {
                "relevant": "completed in 2024" in values["context"]
            },
            rewrite=lambda _: "improved query",
            answer=lambda values: f"Grounded answer from {values['context']}",
        )

        result = service.answer("When was the alpha project completed?")

        self.assertEqual(retriever.queries, [
            "When was the alpha project completed?",
            "improved query",
        ])
        self.assertEqual(result["retry_count"], 1)
        self.assertEqual(result["answer"].splitlines()[0], "Grounded answer from [Source: report.pdf, page 3]")
        self.assertEqual(
            result["sources"],
            [
                {
                    "filename": "report.pdf",
                    "document_id": "doc-1",
                    "page_number": 3,
                    "excerpt": "The alpha project was completed in 2024.",
                }
            ],
        )

    def test_graph_stops_after_two_rewrites(self) -> None:
        retriever = QueueRetriever(
            lambda _: [
                Document(
                    page_content="Unrelated document content.",
                    metadata={"pdf_name": "other.pdf", "page_number": 1},
                )
            ]
        )
        rewrite_count = 0

        def rewrite(_):
            nonlocal rewrite_count
            rewrite_count += 1
            return f"rewrite {rewrite_count}"

        service = self.create_service(
            retriever,
            evaluator=lambda _: {"relevant": False},
            rewrite=rewrite,
            answer=lambda _: self.fail("Answer generation must not run."),
        )

        result = service.answer("Question without matching context")

        self.assertEqual(len(retriever.queries), 3)
        self.assertEqual(result["retry_count"], 2)
        self.assertEqual(result["answer"], "I couldn't find the answer in the uploaded documents.")
        self.assertEqual(result["sources"], [])

    def test_graph_handles_empty_retrieval_without_unnecessary_llm_calls(self) -> None:
        retriever = QueueRetriever(lambda _: [])
        service = self.create_service(
            retriever,
            evaluator=lambda _: self.fail("Relevance evaluation must not run."),
            rewrite=lambda _: self.fail("An empty store should not rewrite queries."),
            answer=lambda _: self.fail("Answer generation must not run."),
        )

        result = service.answer("Question for an empty document store")

        self.assertEqual(len(retriever.queries), 1)
        self.assertEqual(result["retry_count"], 0)
        self.assertEqual(result["answer"], "I couldn't find the answer in the uploaded documents.")


class VectorStoreTests(unittest.TestCase):
    def test_langchain_chroma_adds_persists_retrieves_and_deletes_documents(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            embeddings = FakeEmbeddings()
            embedding_service = EmbeddingService(embeddings=embeddings)
            vector_service = VectorService(
                embedding_service=embedding_service,
                persist_directory=temporary_directory,
            )
            chunks = create_chunks(
                [
                    Document(
                        page_content="Alpha is the primary subject of this document.",
                        metadata={
                            "document_id": "alpha-id",
                            "pdf_name": "alpha.pdf",
                            "page_number": 2,
                        },
                    )
                ]
            )

            self.assertEqual(vector_service.add_documents(chunks), 1)
            self.assertEqual(len(embeddings.document_batches), 1)
            self.assertEqual(vector_service.get_total_chunks(), 1)

            reopened_service = None
            try:
                reopened_service = VectorService(
                    embedding_service=EmbeddingService(embeddings=FakeEmbeddings()),
                    persist_directory=temporary_directory,
                )
                results = reopened_service.get_retriever().invoke("alpha")
                self.assertEqual(results[0].metadata["pdf_name"], "alpha.pdf")
                self.assertEqual(results[0].metadata["page_number"], 2)
                filtered_results = reopened_service.get_retriever(
                    metadata_filter={"pdf_name": "not-alpha.pdf"}
                ).invoke("alpha")
                self.assertEqual(filtered_results, [])
                self.assertEqual(
                    reopened_service.get_document_records()[0]["document_id"],
                    "alpha-id",
                )
                self.assertEqual(reopened_service.delete_document("alpha-id"), 1)
                self.assertEqual(reopened_service.get_total_chunks(), 0)
            finally:
                if reopened_service is not None:
                    reopened_service.client.close()
                vector_service.client.close()


class PDFLoaderTests(unittest.TestCase):
    def test_pypdf_loader_keeps_original_name_id_and_one_based_page_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "stored-id.pdf"
            pdf_path.write_bytes(create_pdf(["First page text.", "Second page text."]))

            documents = load_pdf_documents(pdf_path, "stored-id", "original.pdf")

        self.assertEqual(len(documents), 2)
        self.assertEqual(documents[0].page_content, "First page text.")
        self.assertEqual(documents[1].page_content, "Second page text.")
        self.assertEqual(documents[1].metadata["pdf_name"], "original.pdf")
        self.assertEqual(documents[1].metadata["document_id"], "stored-id")
        self.assertEqual(documents[1].metadata["page_number"], 2)
        self.assertEqual(
            create_chunks(documents)[1].metadata["page_number"],
            2,
        )


class APIIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.embeddings = FakeEmbeddings()
        self.vector_service = VectorService(
            embedding_service=EmbeddingService(embeddings=self.embeddings),
            persist_directory=Path(self.temporary_directory.name) / "vectorstore",
        )
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.state.vector_service = self.vector_service
        self.app.state.pdf_storage_path = Path(self.temporary_directory.name) / "pdfs"
        self.app.state.rag_service = RAGService(
            vector_service=self.vector_service,
            llm_service=LLMService(),
            relevance_evaluator=RunnableLambda(lambda _: {"relevant": True}),
            rewrite_chain=RunnableLambda(lambda _: "rewritten query"),
            answer_chain=RunnableLambda(lambda _: "The answer is 42."),
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        self.vector_service.client.close()
        self.temporary_directory.cleanup()

    def test_multiple_upload_chat_source_attribution_and_document_deletion(self) -> None:
        upload_files = [
            (
                "files",
                ("report.pdf", create_pdf(["report.pdf contains the alpha answer 42."]), "application/pdf"),
            ),
            (
                "files",
                ("appendix.pdf", create_pdf(["The appendix describes the beta topic."]), "application/pdf"),
            ),
            ("files", ("notes.txt", b"%PDF-1.4 invalid extension", "application/pdf")),
        ]
        upload_response = self.client.post("/upload/multiple", files=upload_files)

        self.assertEqual(upload_response.status_code, 200)
        upload_data = upload_response.json()
        self.assertEqual(upload_data["successful"], 2)
        self.assertEqual(upload_data["failed"], 1)
        document_names = {
            document["pdf_name"]
            for document in self.client.get("/documents").json()["document_records"]
        }
        self.assertEqual(document_names, {"report.pdf", "appendix.pdf"})

        document_id = upload_data["results"][0]["document_id"]
        self.assertEqual(upload_data["results"][0]["embedding_dimension"], 3)
        answer_response = self.client.post(
            "/ask",
            json={"question": "What is the alpha answer?"},
        )
        self.assertEqual(answer_response.status_code, 200)
        answer_data = answer_response.json()
        self.assertEqual(answer_data["answer"], "The answer is 42.")
        self.assertEqual(set(answer_data["sources"]), {"report.pdf", "appendix.pdf"})
        self.assertEqual(len(answer_data["source_documents"]), 2)
        self.assertEqual(
            {page["filename"]: page["page_numbers"] for page in answer_data["pages"]},
            {"report.pdf": [1], "appendix.pdf": [1]},
        )

        delete_response = self.client.delete(f"/documents/{document_id}")
        self.assertEqual(delete_response.status_code, 200)
        self.assertEqual(delete_response.json()["deleted_chunks"], 1)
        self.assertEqual(self.vector_service.get_total_chunks(), 1)
        remaining_documents = self.client.get("/documents").json()["documents"]
        self.assertEqual(remaining_documents, ["appendix.pdf"])
        self.assertFalse(
            (Path(self.app.state.pdf_storage_path) / f"{document_id}.pdf").exists()
        )

    def test_single_upload_validation_and_clear_all(self) -> None:
        invalid_response = self.client.post(
            "/upload",
            files={"file": ("invalid.pdf", b"not a PDF", "application/pdf")},
        )
        self.assertEqual(invalid_response.status_code, 400)
        empty_text_response = self.client.post(
            "/upload",
            files={"file": ("empty.pdf", create_pdf([""]), "application/pdf")},
        )
        self.assertEqual(empty_text_response.status_code, 422)

        upload_data = {
            "file": (
                "single.pdf",
                create_pdf(["A single uploaded PDF with alpha content."]),
                "application/pdf",
            )
        }
        upload_response = self.client.post(
            "/upload",
            files=upload_data,
        )
        self.assertEqual(upload_response.status_code, 200)
        document_id = upload_response.json()["document_id"]
        pdf_path = Path(self.app.state.pdf_storage_path) / f"{document_id}.pdf"
        self.assertTrue(pdf_path.is_file())
        self.assertEqual(self.vector_service.get_total_chunks(), 1)

        legacy_delete_response = self.client.delete("/document/single.pdf")
        self.assertEqual(legacy_delete_response.status_code, 200)
        self.assertEqual(self.vector_service.get_total_chunks(), 0)
        self.assertFalse(pdf_path.exists())

        upload_response = self.client.post("/upload", files=upload_data)
        self.assertEqual(upload_response.status_code, 200)
        document_id = upload_response.json()["document_id"]
        pdf_path = Path(self.app.state.pdf_storage_path) / f"{document_id}.pdf"
        clear_response = self.client.delete("/clear")
        self.assertEqual(clear_response.status_code, 200)
        self.assertEqual(self.vector_service.get_total_chunks(), 0)
        self.assertFalse(pdf_path.exists())

    def test_empty_and_invalid_questions_are_rejected(self) -> None:
        self.assertEqual(
            self.client.post("/ask", json={"question": "  "}).status_code,
            422,
        )
        self.assertEqual(
            self.client.post("/ask", json={"question": "x" * 4001}).status_code,
            422,
        )


if __name__ == "__main__":
    unittest.main()
