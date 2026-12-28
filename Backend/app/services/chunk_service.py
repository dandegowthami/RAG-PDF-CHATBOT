from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(
    documents: Sequence[Document] | str,
    metadata: dict[str, str | int] | None = None,
) -> list[Document]:
    if isinstance(documents, str):
        documents = [Document(page_content=documents, metadata=metadata or {})]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))
