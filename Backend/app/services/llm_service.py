import os

from langchain_groq import ChatGroq

from app.core.config import GROQ_MODEL


class LLMService:
    def __init__(self) -> None:
        self._model: ChatGroq | None = None

    @property
    def model(self) -> ChatGroq:
        if self._model is None:
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise RuntimeError("GROQ_API_KEY is not configured.")
            self._model = ChatGroq(
                model=GROQ_MODEL,
                api_key=api_key,
                temperature=0,
            )
        return self._model
