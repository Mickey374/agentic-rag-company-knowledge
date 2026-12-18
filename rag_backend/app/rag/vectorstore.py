import hashlib
import json
import time

from langchain_core.embeddings import Embeddings
from pinecone import Pinecone, ServerlessSpec

from app.core.config import get_settings
from app.core.errors import ServiceSetupError

_embeddings = None
_openai_embeddings = None
_vector_store = None

# Defaults for known models. Other models use the EMBEDDING_DIMENSIONS setting.
EMBEDDING_DIMENSIONS = {
    "all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l6-v2": 384,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


def get_embedding_dimensions(model_name: str | None = None) -> int:
    settings = get_settings()
    if settings.embedding_dimensions is not None:
        return settings.embedding_dimensions
    configured_model = (
        settings.openai_embedding_model if settings.embedding_provider == "openai"
        else settings.huggingface_embedding_model
    )
    name = (model_name or configured_model).strip().lower()
    if name in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[name]
    raise ServiceSetupError("EMBEDDING_DIMENSIONS_NOT_CONFIGURED")


class DimensionCheckedEmbeddings(Embeddings):
    """Catch a model/configuration mismatch before querying or writing Pinecone."""

    def __init__(self, embeddings: Embeddings, dimensions: int):
        self.embeddings = embeddings
        self.dimensions = dimensions

    def _check(self, vector: list[float]) -> list[float]:
        if len(vector) != self.dimensions:
            raise ServiceSetupError("EMBEDDING_DIMENSION_MISMATCH")
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._check(vector) for vector in self.embeddings.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self._check(self.embeddings.embed_query(text))


def get_openai_embeddings():
    global _openai_embeddings
    if _openai_embeddings is None:
        from langchain_openai import OpenAIEmbeddings

        settings = get_settings()
        if not settings.openai_api_key:
            raise ServiceSetupError("OPENAI_NOT_CONFIGURED")
        options = {}
        if settings.embedding_dimensions is not None and settings.openai_embedding_model.startswith("text-embedding-3-"):
            options["dimensions"] = settings.embedding_dimensions
        _openai_embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key,
            request_timeout=settings.provider_timeout_seconds,
            max_retries=1,
            **options,
        )
    return _openai_embeddings


def get_huggingface_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        settings = get_settings()
        model_kwargs = {"device": "cpu"}
        if settings.hf_token:
            model_kwargs["token"] = settings.hf_token
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.huggingface_embedding_model,
            model_kwargs=model_kwargs,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def get_embeddings():
    dimensions = get_embedding_dimensions()
    embeddings = (
        get_openai_embeddings() if get_settings().embedding_provider == "openai"
        else get_huggingface_embeddings()
    )
    return DimensionCheckedEmbeddings(embeddings, dimensions)


def ensure_pinecone_index_exists(*, create: bool = False):
    """Normal requests only validate. Provisioning is an explicit operator action."""
    settings = get_settings()
    if not settings.pinecone_api_key or not settings.pinecone_index_name:
        raise ServiceSetupError("PINECONE_NOT_CONFIGURED")
    dimensions = get_embedding_dimensions()
    client = Pinecone(api_key=settings.pinecone_api_key)
    names = client.list_indexes().names()
    if settings.pinecone_index_name not in names:
        if not create:
            raise ServiceSetupError("PINECONE_INDEX_MISSING")
        client.create_index(
            name=settings.pinecone_index_name, dimension=dimensions, metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    deadline = time.monotonic() + 60
    while True:
        info = client.describe_index(settings.pinecone_index_name)
        dimension = info.get("dimension") if isinstance(info, dict) else info.dimension
        if dimension != dimensions:
            raise ServiceSetupError("PINECONE_DIMENSION_MISMATCH")
        status = info.get("status", {}) if isinstance(info, dict) else info.status
        ready = status.get("ready", False) if isinstance(status, dict) else status.ready
        if ready:
            return client.Index(settings.pinecone_index_name)
        if not create or time.monotonic() >= deadline:
            raise ServiceSetupError("PINECONE_INDEX_NOT_READY")
        time.sleep(1)


def get_vector_store():
    global _vector_store
    if _vector_store is None:
        from langchain_pinecone import PineconeVectorStore

        _vector_store = PineconeVectorStore(
            index=ensure_pinecone_index_exists(),
            embedding=get_embeddings(),
            namespace=get_settings().pinecone_namespace,
        )
    return _vector_store


def get_retriever():
    return get_vector_store().as_retriever(search_kwargs={"k": get_settings().top_k})


def add_documents_to_vector_store(documents):
    documents = list(documents)
    if not documents:
        raise ValueError("No text chunks to index")
    namespace = get_settings().pinecone_namespace
    ids = [
        hashlib.sha256(json.dumps({
            "namespace": namespace,
            "document": doc.metadata.get("document_id", doc.metadata.get("source", "")),
            "page": doc.metadata.get("page"), "row": doc.metadata.get("row"),
            "record": doc.metadata.get("record"), "start": doc.metadata.get("start_index"),
            "content": doc.page_content,
        }, sort_keys=True).encode()).hexdigest()
        for doc in documents
    ]
    return get_vector_store().add_documents(documents, ids=ids)
