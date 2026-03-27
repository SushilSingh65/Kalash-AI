# ============================================================
# rag_engine.py — RAG (Retrieval-Augmented Generation)
# Lets Kalash AI read your documents (PDF, TXT, MD) and
# answer questions based on their content. Runs 100% locally.
# ============================================================

import os
import chromadb
from chromadb.utils import embedding_functions
from config import CONFIG


class RAGEngine:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=CONFIG["vectorstore_path"])
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=CONFIG["embedding_model"]
        )
        self.collection = self.client.get_or_create_collection(
            name="kalash_docs",
            embedding_function=self.embed_fn
        )

    # ── Loading ──────────────────────────────────────────────

    def load_documents(self):
        """Scan docs folder and index any new files."""
        folder = CONFIG["docs_folder"]
        os.makedirs(folder, exist_ok=True)
        files = [f for f in os.listdir(folder)
                 if f.lower().endswith((".txt", ".pdf", ".md"))]
        if not files:
            print(f"[RAG] No documents in '{folder}'. Add .txt / .pdf / .md files there.")
            return
        for filename in files:
            path = os.path.join(folder, filename)
            print(f"[RAG] Indexing: {filename}")
            text = self._read_pdf(path) if filename.lower().endswith(".pdf") \
                   else open(path, "r", encoding="utf-8", errors="ignore").read()
            chunks = self._split(text, filename)
            self._store(chunks)
        print(f"[RAG] Total chunks in store: {self.collection.count()}")

    def _read_pdf(self, path):
        try:
            import fitz
            return "".join(p.get_text() for p in fitz.open(path))
        except Exception as e:
            print(f"[RAG] PDF read error: {e}")
            return ""

    def _split(self, text, source):
        size, overlap = CONFIG["chunk_size"], CONFIG["chunk_overlap"]
        chunks, start = [], 0
        while start < len(text):
            chunk = text[start:start + size].strip()
            if chunk:
                chunks.append({
                    "text":     chunk,
                    "source":   source,
                    "chunk_id": f"{source}__{start}"
                })
            start += size - overlap
        return chunks

    def _store(self, chunks):
        existing = set(self.collection.get()["ids"])
        new = [c for c in chunks if c["chunk_id"] not in existing]
        if not new:
            return
        self.collection.add(
            documents=[c["text"]      for c in new],
            metadatas=[{"source": c["source"]} for c in new],
            ids=      [c["chunk_id"]  for c in new]
        )
        print(f"[RAG]   Stored {len(new)} new chunks.")

    # ── Searching ────────────────────────────────────────────

    def search(self, query: str) -> str:
        """Return formatted context string for a query, or '' if nothing found."""
        if self.collection.count() == 0:
            return ""
        results = self.collection.query(
            query_texts=[query],
            n_results=min(CONFIG["top_k_results"], self.collection.count())
        )
        docs, metas = results["documents"][0], results["metadatas"][0]
        if not docs:
            return ""
        parts = [f"[Source: {m.get('source','?')}]\n{d}" for d, m in zip(docs, metas)]
        return "\n\n---\n\n".join(parts)

    def count(self):
        return self.collection.count()
