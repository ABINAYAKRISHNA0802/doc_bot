import os
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def build_index(chunks: list[Document]) -> FAISS:
    """
    Embeds document chunks and builds a FAISS vector index for semantic search.
    Uses a lightweight sentence-transformers model that runs locally.
    """
    if not chunks:
        raise ValueError("No chunks provided — cannot build index.")

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    index = FAISS.from_documents(chunks, embeddings)
    return index
