import asyncio
from contextlib import suppress
import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from app.api.schemas import ChatResponse, QuestionRequest, chat_response
from app.api.security import require_admin, require_service
from app.core.config import get_settings
from app.core.errors import ServiceSetupError
from app.rag.workflow import ask_question_async, stream_question
from app.rag.vectorstore import add_documents_to_vector_store
from app.services.ingestion import (
    SUPPORTED_FILE_TYPES,
    chunk_documents,
    load_documents_from_file,
)
from app.services.audit import write_audit

router = APIRouter(tags=["RAG API"])
logger = logging.getLogger(__name__)
APP_DIRECTORY = Path(__file__).resolve().parents[1]


def report_failure(error: Exception, request_id: str, *, ingest: bool = False) -> dict:
    """Log code locations, not raw exception strings, source lines, or local values."""
    detail = {
        "code": "INGEST_FAILED" if ingest else "CHAT_FAILED",
        "message": "Document indexing failed." if ingest else "The knowledge service could not complete this request.",
        "request_id": request_id,
    }
    if isinstance(error, ServiceSetupError):
        detail.update(code=error.code, message=error.message)
    location = "unknown"
    traceback = error.__traceback__
    while traceback is not None:
        filename = Path(traceback.tb_frame.f_code.co_filename)
        if filename.is_relative_to(APP_DIRECTORY):
            location = f"{filename.relative_to(APP_DIRECTORY)}:{traceback.tb_lineno}:{traceback.tb_frame.f_code.co_name}"
        traceback = traceback.tb_next
    status = getattr(error, "status_code", None)
    logger.warning(
        "%s failed request_id=%s code=%s type=%s location=%s provider_status=%s",
        "Ingestion" if ingest else "Chat", request_id, detail["code"],
        type(error).__name__, location, status if isinstance(status, int) else "unknown",
    )
    return detail


def audit_result(question: str, response: ChatResponse) -> None:
    try:
        write_audit(question, response.source_used, response.trace, response.request_id)
    except Exception as error:
        logger.error(
            "Audit write failed request_id=%s type=%s",
            response.request_id,
            type(error).__name__,
        )


@router.get("/health")
@router.post("/health", include_in_schema=False)
def health_check() -> dict:
    return {"status": "ok", "service": get_settings().app_name}


@router.post(
    "/chat", response_model=ChatResponse, dependencies=[Depends(require_service)]
)
async def chat_with_rag(payload: QuestionRequest) -> ChatResponse:
    request_id = str(uuid4())
    try:
        async with asyncio.timeout(get_settings().chat_timeout_seconds):
            result = await ask_question_async(payload.question)
            response = chat_response(result, request_id)
            await run_in_threadpool(audit_result, payload.question, response)
            return response
    except TimeoutError as error:
        raise HTTPException(
            504, detail={"code": "CHAT_TIMEOUT", "request_id": request_id}
        ) from error
    except Exception as error:
        raise HTTPException(
            503 if isinstance(error, ServiceSetupError) else 502,
            detail=report_failure(error, request_id),
        ) from error


@router.post("/chat/stream", dependencies=[Depends(require_service)])
async def chat_stream(payload: QuestionRequest, request: Request):
    request_id = str(uuid4())

    async def events():
        sequence = 0

        def encode(event, data):
            nonlocal sequence
            sequence += 1
            envelope = {**data, "request_id": request_id, "sequence": sequence}
            return f"id: {sequence}\nevent: {event}\ndata: {json.dumps(envelope)}\n\n"

        yield encode("run.started", {})
        iterator = stream_question(payload.question)
        pending = None
        completed = False
        try:
            async with asyncio.timeout(get_settings().chat_timeout_seconds):
                while True:
                    if pending is None:
                        pending = asyncio.create_task(anext(iterator))
                    ready, _ = await asyncio.wait(
                        {pending},
                        timeout=get_settings().stream_heartbeat_seconds,
                    )
                    if await request.is_disconnected():
                        return
                    if not ready:
                        yield ": keepalive\n\n"
                        continue
                    try:
                        event, data = pending.result()
                    except StopAsyncIteration:
                        break
                    pending = None
                    if event == "result":
                        response = chat_response(data, request_id)
                        await run_in_threadpool(
                            audit_result, payload.question, response
                        )
                        yield encode("run.completed", response.model_dump())
                        completed = True
                        break
                    yield encode(event, data)
                if not completed:
                    yield encode(
                        "run.failed",
                        {
                            "code": "INCOMPLETE_RUN",
                            "message": "The run ended without an answer.",
                        },
                    )
        except TimeoutError:
            yield encode(
                "run.failed",
                {"code": "CHAT_TIMEOUT", "message": "The request timed out."},
            )
        except Exception as error:
            yield encode("run.failed", report_failure(error, request_id))
        finally:
            if pending is not None:
                pending.cancel()
                with suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                    await pending
            await iterator.aclose()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
            "X-Request-ID": request_id,
        },
    )


@router.post("/ingest", dependencies=[Depends(require_service), Depends(require_admin)])
def ingest_file(file: UploadFile = File(...)) -> dict:
    """Bounded prototype ingestion; durable upload jobs are the next storage phase."""
    request_id = str(uuid4())
    settings = get_settings()
    filename = Path((file.filename or "").replace("\\", "/")).name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_FILE_TYPES:
        raise HTTPException(400, detail="Unsupported file type")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        digest = hashlib.sha256()
        size = 0
        with NamedTemporaryFile(dir=upload_dir, suffix=suffix, delete=False) as output:
            temporary_path = Path(output.name)
            while block := file.file.read(64 * 1024):
                size += len(block)
                if size > settings.max_upload_bytes:
                    raise HTTPException(413, detail="File exceeds the upload limit")
                digest.update(block)
                output.write(block)
        if not size:
            raise HTTPException(422, detail="The uploaded file is empty")
        document_id = hashlib.sha256(
            f"{filename}:{digest.hexdigest()}".encode()
        ).hexdigest()
        try:
            docs = load_documents_from_file(temporary_path)
        except Exception as error:
            raise HTTPException(422, detail="The file could not be parsed") from error
        docs = [doc for doc in docs if doc.page_content.strip()]
        if not docs:
            raise HTTPException(
                422, detail="No readable text found; scanned files need OCR"
            )
        if (
            sum(len(doc.page_content) for doc in docs)
            > settings.max_document_characters
        ):
            raise HTTPException(413, detail="Extracted text exceeds the document limit")
        for doc in docs:
            doc.metadata.update(source=filename, document_id=document_id)
        chunks = chunk_documents(docs)
        ids = add_documents_to_vector_store(chunks)
        return {
            "status": "success",
            "message": f"File '{filename}' indexed successfully.",
            "document_id": document_id,
            "document_count": len(docs),
            "chunked_document_count": len(chunks),
            "document_ids": ids,
        }
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            503 if isinstance(error, ServiceSetupError) else 502,
            detail=report_failure(error, request_id, ingest=True),
        ) from error
    finally:
        file.file.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
