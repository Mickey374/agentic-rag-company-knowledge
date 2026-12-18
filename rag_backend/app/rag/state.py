from typing import List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class RouteDecision(BaseModel):
    """
    Represents a decision made by the routing agent.
    """

    route: Literal["kb", "direct"] = Field(
        description="Use kb for questions that can be answered with the knowledge base, and direct for questions that require a direct answer from the LLM.",
    )


class EvidenceGrade(BaseModel):
    """
    Represents the grade of evidence for a retrieved document.
    """

    grade: Literal["good", "weak"] = Field(
        description="good for documents that are highly relevant and provide strong evidence, weak for documents that are less relevant or provide weak evidence.",
    )


class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(min_length=2, max_length=3000)


class AgentState(TypedDict):
    """
    Represents the state of the agent, including the question, retrieved documents, and routing decision.
    """

    question: str
    current_query: str
    kb_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: int
    trace: List[str]
    citations: List[dict]
