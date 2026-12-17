import os
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


def build_index(chunks: list[Document]) -> FAISS:
    """
    Embeds document chunks and builds a FAISS vector index.
    Embedding model is loaded on first call (lazy load) to save startup memory.
    """
    if not chunks:
        raise ValueError("No chunks provided — cannot build index.")

    # Import here (not at module level) so model loads only when needed
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError:
        from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return FAISS.from_documents(chunks, embeddings)
