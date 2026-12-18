from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class QuestionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=2, max_length=3000)


class Citation(BaseModel):
    title: str
    url: str = ""
    type: Literal["private_kb", "web"]
    document_id: str | None = None
    page: int | None = None
    row: int | None = None


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    source_used: Literal["private_kb", "web_search", "direct", "insufficient_evidence"]
    trace: list[str]
    citations: list[Citation]
    rewritten_query: str


def chat_response(result: dict, request_id: str) -> ChatResponse:
    return ChatResponse(
        request_id=request_id,
        answer=result["answer"],
        source_used=result["source_used"],
        trace=result.get("trace", []),
        citations=result.get("citations", []),
        rewritten_query=result["current_query"],
    )
