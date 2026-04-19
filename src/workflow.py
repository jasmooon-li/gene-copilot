from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from src.agents.generator import generator_node
from src.agents.researcher import researcher_node
from src.agents.reviewer import reviewer_node
from src.state import GraphState


def finalize_node(state: GraphState) -> dict:
    return {"final_report": (state.get("draft_report") or "").strip()}


def bump_revision_node(state: GraphState) -> dict:
    return {"revision_number": (state.get("revision_number") or 0) + 1}


def route_after_review(state: GraphState) -> str:
    fb = (state.get("feedback") or "").strip()
    upper = fb.upper()
    if upper == "APPROVE" or upper.startswith("APPROVE"):
        return "finish"
    if (state.get("revision_number") or 0) > 2:
        return "finish"
    return "revise"


def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)
    graph.add_node("researcher", researcher_node)
    graph.add_node("generator", generator_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("bump_revision", bump_revision_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "generator")
    graph.add_edge("generator", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"finish": "finalize", "revise": "bump_revision"},
    )
    graph.add_edge("bump_revision", "generator")
    graph.add_edge("finalize", END)
    return graph


def get_compiled_workflow():
    return build_graph().compile()


def run_workflow(
    user_query: str,
    *,
    gene_sequence: str = "",
    revision_number: int = 0,
) -> GraphState:
    app = get_compiled_workflow()
    initial: GraphState = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "gene_sequence": gene_sequence,
        "prediction_result": {},
        "retrieved_docs": [],
        "draft_report": "",
        "final_report": "",
        "feedback": "",
        "revision_number": revision_number,
    }
    return app.invoke(initial)
