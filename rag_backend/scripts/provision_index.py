"""Explicitly provision the configured Pinecone index. Never delete existing indexes."""
from app.rag.vectorstore import ensure_pinecone_index_exists


if __name__ == "__main__":
    ensure_pinecone_index_exists(create=True)
    print("Configured index is ready. No existing index was deleted.")
