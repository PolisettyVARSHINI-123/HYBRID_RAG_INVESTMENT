"""Hybrid retrieval using FAISS dense search + BM25 lexical search + RRF."""
import re
from pathlib import Path
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import settings, validate_settings


def _tokens(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())

class HybridRetriever:
    def __init__(self, top_k: int | None = None):
        validate_settings()
        index_path = settings.storage_dir / "faiss_index"
        if not (index_path / "index.faiss").is_file():
            raise FileNotFoundError("FAISS index not found. Run `python -m src.ingest` first.")
        embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
        )
        # Loading a locally generated index is safe here; it contains our own document data.
        self.vectorstore = FAISS.load_local(
            str(index_path), embeddings, allow_dangerous_deserialization=True
        )
        self.documents = list(self.vectorstore.docstore._dict.values())
        if not self.documents:
            raise ValueError("The saved index contains no documents.")
        self.bm25 = BM25Okapi([_tokens(d.page_content) for d in self.documents])
        self.top_k = top_k or settings.top_k
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")

    def search(self, query: str) -> list[Document]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Please enter a non-empty question.")
        dense = self.vectorstore.similarity_search(query, k=self.top_k)
        scores = self.bm25.get_scores(_tokens(query))
        lexical_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:self.top_k]
        lexical = [self.documents[i] for i in lexical_indices]
        # Reciprocal Rank Fusion combines rankings without mixing incompatible score scales.
        fused: dict[str, tuple[Document, float]] = {}
        for ranking in (dense, lexical):
            for rank, doc in enumerate(ranking, start=1):
                key = f"{doc.metadata.get('source','')}:{doc.metadata.get('page','')}:{doc.metadata.get('start_index','')}:{hash(doc.page_content)}"
                old = fused.get(key, (doc, 0.0))
                fused[key] = (doc, old[1] + 1.0 / (60 + rank))
        return [item[0] for item in sorted(fused.values(), key=lambda x: x[1], reverse=True)[:self.top_k]]
