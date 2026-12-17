import os
import warnings

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_community.embeddings import FastEmbedEmbeddings


def build_index(chunks: list[Document]) -> FAISS:
    """
    Embeds document chunks and builds a FAISS vector index.
    Uses FastEmbed (no torch, ~50MB) instead of sentence-transformers (~800MB).
    Works within Render free tier 512MB RAM limit.
    """
    if not chunks:
        raise ValueError("No chunks provided — cannot build index.")

    embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    return FAISS.from_documents(chunks, embeddings)
