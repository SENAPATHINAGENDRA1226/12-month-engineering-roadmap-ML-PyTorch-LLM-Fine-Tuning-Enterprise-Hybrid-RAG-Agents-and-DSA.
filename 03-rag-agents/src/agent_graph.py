"""LangGraph routing skeleton for SQL, retrieval, and answer synthesis."""

from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph


class AgentState(TypedDict, total=False):
    question: str
    route: Literal["sql", "rag", "hybrid"]
    sql_result: str
    rag_result: str
    answer: str
    token_usage: int


def router(state: AgentState) -> AgentState:
    raise NotImplementedError("Add a model-backed route classifier.")


def sql_analyst(state: AgentState) -> AgentState:
    raise NotImplementedError("Connect the guarded read-only SQL tool.")


def rag_retriever(state: AgentState) -> AgentState:
    raise NotImplementedError("Connect Qdrant hybrid retrieval.")


def synthesizer(state: AgentState) -> AgentState:
    raise NotImplementedError("Synthesize grounded tool results into an answer.")


def route_tools(state: AgentState) -> str:
    route = state.get("route")
    if route == "sql":
        return "sql_analyst"
    if route == "rag":
        return "rag_retriever"
    if route == "hybrid":
        return "sql_analyst"
    raise ValueError(f"Unsupported route: {route!r}")


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", router)
    graph.add_node("sql_analyst", sql_analyst)
    graph.add_node("rag_retriever", rag_retriever)
    graph.add_node("synthesizer", synthesizer)
    graph.set_entry_point("router")
    graph.add_conditional_edges(
        "router",
        route_tools,
        {
            "sql_analyst": "sql_analyst",
            "rag_retriever": "rag_retriever",
        },
    )
    graph.add_conditional_edges(
        "sql_analyst",
        lambda state: (
            "rag_retriever" if state.get("route") == "hybrid" else "synthesizer"
        ),
        {"rag_retriever": "rag_retriever", "synthesizer": "synthesizer"},
    )
    graph.add_edge("rag_retriever", "synthesizer")
    graph.add_edge("synthesizer", END)
    return graph.compile()
