import logging
from typing import Literal
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END
from app.core.config import get_settings
from app.rag.state import AgentState, RouteDecision, EvidenceGrade
from app.rag.vectorstore import get_retriever

logger = logging.getLogger(__name__)
settings = get_settings()

_llm = None
_web_search = None


def llm():
    global _llm
    if llm is None:
        if not settings.groq_dev_api_key:
            raise RuntimeError(
                "GROQ_DEV_API_KEY is not set in the environment variables."
            )
        _llm = ChatGroq(
            api_key=settings.groq_dev_api_key,
            model=settings.groq_model,
            temperature=0.0,
        )
    return _llm


def web_search():
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError(
                "TAVILY_API_KEY is not set in the environment variables."
            )
        _web_search = TavilySearch(
            api_key=settings.tavily_api_key,
            max_results=settings.top_k,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search


def add_trace(state: AgentState, message: str) -> None:
    """
    Adds a trace message to the agent's state.

    Args:
        state (AgentState): The current state of the agent.
        message (str): The trace message to add.
    """
    return [*state.get("trace", []), message]


def route_question(state: AgentState):
    """
    Routes the question based on the current state.

    Args:
        state (AgentState): The current state of the agent.

    Returns:
        RouteDecision: The routing decision.
    """
    router = llm().with_structured_output(RouteDecision, method="json_mode")
    decision = router.invoke(f"""
        You route questions for an enterprise IT support assistant.
        Use `kb` for questions about company's policies, VPN, password reset, methodologies, 
        MFA, laptop setup, software access, security, email, devices, troubleshooting, or
        technology support.
        Use `direct` for questions that require a direct answer from the LLM, such as
        questions about general knowledge, programming, or other topics not covered by the knowledge base.

        Question: {state['question']}

        Return the decision in JSON format with the following structure:
        {{
            "route": "kb" or "direct"
        }}
    """)

    return {
        "source_used": decision.route,
        "trace": add_trace(state, f"Router -> {decision.route}"),
    }


def route_after_router(
    state: AgentState,
) -> Literal["retrieve_kb", "direct_answer"]:
    """
    This function determines the next step in the routing process based on the agent's state.
    """

    return "retrieve_kb" if state["source_used"] == "kb" else "direct_answer"


def retrieve_kb(agent_state: AgentState):
    """
    This function retrieves documents from the knowledge base based on the agent's state.
    """
    docs = get_retriever().invoke(agent_state["current_query"])
    return {
        "kb_docs": docs,
        "trace": add_trace(
            agent_state, f"Private KB retrieval -> {len(docs)} documents from KB"
        ),
    }


def grade_kb_evidence(agent_state: AgentState):
    """
    This function grades the evidence retrieved from the knowledge base based on the agent's state.
    """
    grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
    context = "\n\n".join(
        f"Source {d.metadata.get('source', 'unknown')}\n{d.page_content}"
        for d in agent_state["kb_docs"]
    )
    grade = grader.invoke(f"""
        You are grading the relevance of documents retrieved from a knowledge base for an enterprise IT support assistant.
        Grade the documents as "good" if they are highly relevant and provide strong evidence for answering the question.
        Grade them as "weak" if they are less relevant or provide weak evidence.

        Question: {agent_state['question']}
        Private company knowledge base evidence: {context}
        Retrieved Documents: {agent_state['kb_docs']}

        Return the grade in JSON format with the following structure:
        {{ "grade": "good" }} or {{ "grade": "weak" }} 
    """)

    return {
        "kb_grade": grade.grade,
        "trace": add_trace(agent_state, f"KB Evidence Grading -> {grade.grade}"),
    }


def after_kb(
    agent_state: AgentState,
) -> Literal["generate_from_kb", "search_web"]:
    """
    This function decides the next step in the routing process based on the agent's state.
    """
    return "generate_from_kb" if agent_state["kb_grade"] == "good" else "search_web"


def search_web(agent_state: AgentState):
    """
    This function performs a web search based on the agent's state.
    """
    results = web_search().invoke({"query": agent_state["current_query"]})
    lines, citations = [], []

    if isinstance(results, dict):
        if results.get("answer"):
            lines.append("Search answer: " + results["answer"])
        for item in results.get("results", []):
            title, url, content = (
                item.get("title", ""),
                item.get("url", ""),
                item.get("content", ""),
            )
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})

    else:
        lines.append("Search results: " + str(results))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(
            agent_state,
            f"Web Fallback -> Tavily search returned {len(citations)} results",
        ),
    }


def grade_web_evidence(agent_state: AgentState):
    """
    This function grades the evidence retrieved from the web search based on the agent's state.
    """
    grader = llm().with_structured_output(EvidenceGrade, method="json_mode")
    grade = grader.invoke(f"""
        You are grading the relevance of documents retrieved from a web search for an enterprise IT support assistant.
        Grade the documents as "good" if they are highly relevant and provide strong evidence for answering the question.
        Grade them as "weak" if they are less relevant or provide weak evidence.

        Question: {agent_state['question']}
        Web search results: {agent_state['web_results']}

        Return the grade in JSON format with the following structure:
        {{ "grade": "good" }} or {{ "grade": "weak" }} 
    """)

    return {
        "web_grade": grade.grade,
        "trace": add_trace(
            agent_state, f"Web Evidence Grading -> {grade.grade.upper()}"
        ),
    }


def after_web(
    agent_state: AgentState,
) -> Literal["generate_from_web", "rewrite_query", "answer_insufficient"]:
    """
    This function decides the next step in the routing process based on the agent's state.
    """
    if agent_state["web_grade"] == "good":
        return "generate_from_web"
    elif agent_state["retry_count"] < settings.max_retries:
        return "rewrite_query"
    else:
        return "answer_insufficient"


def rewrite_query(agent_state: AgentState):
    """
    This function rewrites the query based on the agent's state.
    """
    rewriter = llm().with_structured_output(
        {"rewritten_query": str}, method="json_mode"
    )
    rewritten = rewriter.invoke(f"""
        You are rewriting a question for an enterprise IT support assistant to improve search results.
        The original question is: {agent_state['question']}
        The previous query was: {agent_state['current_query']}
        The web search results were: {agent_state['web_results']}

        Rewrite the query to be more specific and relevant to the original question, while considering the previous query and web search results.

        Return the rewritten query in JSON format with the following structure:
        {{ "rewritten_query": "..." }}
    """).content.strip()

    return {
        "current_query": rewritten.rewritten_query,
        "retry_count": agent_state["retry_count"] + 1,
        "trace": add_trace(
            agent_state,
            f"Query Rewriting -> Rewritten query: {rewritten.rewritten_query}",
        ),
    }


def generate_from_kb(agent_state: AgentState):
    """
    This function generates an answer from the knowledge base based on the agent's state.
    """
    generator = llm().with_structured_output({"answer": str}, method="json_mode")
    context = "\n\n".join(
        f"Source {d.metadata.get('source', 'unknown')}\n{d.page_content}"
        for d in agent_state["kb_docs"]
    )
    answer = generator.invoke(f"""
        You are generating an answer for an enterprise IT support assistant based on retrieved documents from a private knowledge base.
        Be concise, actionable and safe. If steps are present, provide them clearly. 
        Do not invent information. If the answer is not present in the documents, say "I don't know" and do not attempt to answer.
        If present, provide the source of the information in the answer. If multiple sources are present, provide all sources in the answer.
        
        Use the following documents to answer the question: {context}
        Question: {agent_state['question']}
    """).content

    citations = []
    seen_sources = set()

    for doc in agent_state["kb_docs"]:
        source = doc.metadata.get("source", "Private KB")
        if source not in seen_sources:
            seen_sources.add(source)
            citations.append(
                {"title": source.split("/")[-1], "url": "", "type": "private_kb"}
            )

    return {
        "answer": answer,
        "source_used": "private_kb",
        "citations": citations,
        "trace": add_trace(agent_state, f"Answer Generation from KB -> {answer}"),
    }


def generate_from_web(agent_state: AgentState):
    """
    This function generates an answer from the web search results based on the agent's state.
    """
    generator = llm().with_structured_output({"answer": str}, method="json_mode")
    answer = generator.invoke(f"""
        You are generating an answer for an enterprise IT support copilot based on retrieved documents from a web search. 
        The private knowledge base did not have sufficient information to answer the question.
        Answer ONLY from the web search results. Be concise, actionable and safe. If steps are present, provide them clearly.
        Clearly state that the answer may need IT validation before implementation.
        
        Question: {agent_state['question']}
        Web search results: {agent_state['web_results']}
    """).content

    return {
        "answer": answer,
        "source_used": "web_search",
        "trace": add_trace(agent_state, f"Answer Generation from Web -> {answer}"),
    }


def direct_answer(agent_state: AgentState):
    """
    This function generates a direct answer from the LLM based on the agent's state.
    """
    generator = llm().with_structured_output({"answer": str}, method="json_mode")
    answer = generator.invoke(f"""
        You are generating a direct answer for an enterprise IT support copilot. 
        Be concise and natural.
        
        Question: {agent_state['question']}
    """).content

    return {
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(agent_state, "Direct Answer Generation -> no retrieval"),
    }


def answer_insufficient(agent_state: AgentState):
    """
    This function generates a response indicating that the answer is insufficient based on the agent's state.
    """
    return {
        "answer": "I'm sorry, I couldn't find sufficient information to answer your question. Please contact IT support for further assistance.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(agent_state, "Answer Insufficient -> no answer generated"),
    }


def build_graph():
    """
    This function builds the state graph for the RAG workflow.
    """
    graph = StateGraph(AgentState, START, END)

    for name, func in {
        "route_question": route_question,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb_evidence,
        "search_web": search_web,
        "grade_web": grade_web_evidence,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": answer_insufficient,
    }.items():
        graph.add_node(name, func)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edge(
        "route_question",
        route_after_router,
        {
            "retrieve_kb": "retrieve_kb",
            "direct_answer": "direct_answer",
        },
    )
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edge(
        "grade_kb",
        after_kb,
        {
            "generate_from_kb": "generate_from_kb",
            "search_web": "search_web",
        },
    )
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edge(
        "grade_web",
        after_web,
        {
            "generate_from_web": "generate_from_web",
            "rewrite_query": "rewrite_query",
            "answer_insufficient": "insufficient",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)
    return graph.compile()


agent_workflow_graph = build_graph()


def ask_question(question: str):
    """
    This function initiates the RAG workflow for a given question.

    Args:
        question (str): The question to be answered.

    Returns:
        dict: The final state of the agent after processing the question.
    """
    initial_state: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
    }
    return agent_workflow_graph.invoke(initial_state)
