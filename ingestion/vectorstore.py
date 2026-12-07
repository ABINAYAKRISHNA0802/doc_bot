import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_core.documents import Document

class SimpleTFIDFIndex:
    """FAISS ku badhila light-weight TF-IDF index. Same interface."""
    def __init__(self, chunks: list[Document]):
        self.chunks = chunks
        self.texts = [d.page_content for d in chunks]
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        self.vectors = self.vectorizer.fit_transform(self.texts)

    def similarity_search(self, query: str, k: int = 4):
        if not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.vectors)[0]
        top_idx = np.argsort(scores)[::-1][:k]
        # Score 0 va iruntha kooda top docs ah return pannu
        return [self.chunks[i] for i in top_idx]

def build_index(chunks: list[Document]):
    if not chunks:
        raise ValueError("[ERROR] Chunks empty - index uruvakka mudiyathu.")
    print(f"[INFO] {len(chunks)} chunks-ai TF-IDF index-la serkirom... (No model download)")
    index = SimpleTFIDFIndex(chunks)
    print(f"[INFO] TF-IDF index thayar. {len(chunks)} vectors semikkappattana.")
    return index