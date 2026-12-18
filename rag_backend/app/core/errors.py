"""Known setup failures with fixed messages safe to return through the API."""

SETUP_MESSAGES = {
    "GROQ_NOT_CONFIGURED": "Set GROQ_MODEL and either GROQ_API_KEY or GROQ_DEV_API_KEY on the server, then restart it.",
    "WEB_SEARCH_NOT_CONFIGURED": "Set TAVILY_API_KEY on the server for web fallback, then restart it.",
    "PINECONE_NOT_CONFIGURED": "Set PINECONE_API_KEY and PINECONE_INDEX_NAME on the server, then restart it.",
    "PINECONE_INDEX_MISSING": "The configured Pinecone index does not exist. From rag_backend, run python -m scripts.provision_index with the intended configuration.",
    "PINECONE_DIMENSION_MISMATCH": "Pinecone dimension mismatch. Choose an index matching the embedding model and dimensions. Existing data was not changed.",
    "PINECONE_INDEX_NOT_READY": "The configured Pinecone index is not ready. Wait for provisioning to finish before retrying.",
    "OPENAI_NOT_CONFIGURED": "Set OPENAI_API_KEY on the server when EMBEDDING_PROVIDER=openai, then restart it.",
    "EMBEDDING_DIMENSIONS_NOT_CONFIGURED": "Set EMBEDDING_DIMENSIONS to the selected model's output size before provisioning its index.",
    "EMBEDDING_DIMENSION_MISMATCH": "Embedding output does not match EMBEDDING_DIMENSIONS. Check the model and index configuration.",
}


class ServiceSetupError(RuntimeError):
    """Only fixed messages belong here, never provider responses or setting values."""

    def __init__(self, code: str):
        self.code = code
        self.message = SETUP_MESSAGES[code]
        super().__init__(self.message)
