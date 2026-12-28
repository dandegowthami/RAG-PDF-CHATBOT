import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.embeddings import Embeddings

from app.core.config import EMBEDDING_DEVICE, EMBEDDING_MODEL


class EmbeddingService:
    def __init__(
        self,
        embeddings: Embeddings | None = None,
        model_name: str = EMBEDDING_MODEL,
    ) -> None:
        self.embeddings = (
            embeddings
            if embeddings is not None
            else HuggingFaceEmbeddings(
                model_name=model_name,
                model_kwargs={"device": EMBEDDING_DEVICE},
                encode_kwargs={"normalize_embeddings": False},
            )
        )
        self._embedding_dimension: int | None = None

    @property
    def embedding_dimension(self) -> int:
        if self._embedding_dimension is None:
            model = getattr(self.embeddings, "client", None)
            if model is None:
                model = getattr(self.embeddings, "_client", None)
            get_dimension = None
            if model is not None:
                get_dimension = getattr(model, "get_embedding_dimension", None)
                if get_dimension is None:
                    get_dimension = getattr(
                        model,
                        "get_sentence_embedding_dimension",
                        None,
                    )
            if get_dimension is not None:
                self._embedding_dimension = int(get_dimension())
            else:
                self._embedding_dimension = len(self.embeddings.embed_query(""))
        return self._embedding_dimension

    def generate_embeddings(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.embeddings.embed_documents(texts))

    def generate_query_embedding(self, question: str) -> np.ndarray:
        return np.asarray(self.embeddings.embed_query(question))
