from pathlib import Path
from fastapi import APIRouter, File, UploadFile, HTTPException, Header
from pydantic import BaseModel, Field
from app.core.config import get_settings
from app.rag.workflow import ask_question
from app.rag.vectorstore import add_documents_to_vector_store
from app.services.ingestion import (
    load_documents_from_file,
    chunk_documents,
    SUPPORTED_FILE_TYPES,
)
from app.services.audit import write_audit

router = APIRouter(prefix="/api", tags=["RAG API"])
settings = get_settings()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)


@router.post("/health")
def health_check() -> dict:
    """
    Health check endpoint to verify the service is running.

    Returns:
        dict: A dictionary indicating the service status.
    """
    return {"status": "ok", "service": settings.app_name}


@router.post("/chat")
def chat_with_rag(payload: QuestionRequest) -> dict:
    """
    Handles the RAG (Retrieval-Augmented Generation) process for a given question.

    Args:
        question (str): The question to be answered.

    Returns:
        dict: A dictionary containing the answer and the source used.
    """
    try:
        result = ask_question(payload.question)
        write_audit(payload.question, result["source_used"], result["trace"], "")
        return {
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", ""),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/ingest")
async def ingest_file(
    file: UploadFile = File(...), x_admin_key: str = Header(default="")
) -> dict:
    """
    Ingests a file and adds its content to the vector store.

    Args:
        file (UploadFile): The file to be ingested.
        x_admin_key (str): The admin key for authentication.

    Returns:
        dict: A dictionary indicating the ingestion status.
    """
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=403, detail="Invalid admin key")

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_FILE_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / Path(file.filename).name
    file_path.write_bytes(await file.read())
    docs = load_documents_from_file(file_path)
    chunked_docs = chunk_documents(docs)
    ids = add_documents_to_vector_store(chunked_docs)

    return {
        "status": "success",
        "message": f"File '{file.filename}' ingested successfully.",
        "document_count": len(docs),
        "chunked_document_count": len(chunked_docs),
        "document_ids": ids,
    }
