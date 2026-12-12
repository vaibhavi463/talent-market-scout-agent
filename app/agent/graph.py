"""Stage 5 LangGraph workflow with MemorySaver, HITL, Adzuna retrieval, and market reporting."""

from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes import (
    analyze_market_node,
    analyze_request_node,
    build_report_node,
    clarification_node,
    deduplicate_node,
    fetch_jobs_node,
    initialize_node,
    normalize_node,
    prepare_search_node,
    route_after_fetch,
    route_after_validation,
    validate_request_node,
)
from app.agent.state import AgentState


def build_graph(
    checkpointer: Optional[BaseCheckpointSaver[str]] = None,
) -> CompiledStateGraph:
    """Build and compile the Stage 5 Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("initialize", initialize_node)
    builder.add_node("analyze_request", analyze_request_node)
    builder.add_node("validate_request", validate_request_node)
    builder.add_node("clarification_node", clarification_node)
    builder.add_node("prepare_search", prepare_search_node)
    builder.add_node("fetch_jobs", fetch_jobs_node)
    builder.add_node("normalize", normalize_node)
    builder.add_node("deduplicate", deduplicate_node)
    builder.add_node("analyze_market", analyze_market_node)
    builder.add_node("build_report", build_report_node)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "analyze_request")
    builder.add_edge("analyze_request", "validate_request")
    builder.add_conditional_edges(
        "validate_request",
        route_after_validation,
        {
            "clarification_node": "clarification_node",
            "prepare_search": "prepare_search",
            "__end__": END,
        },
    )
    builder.add_edge("clarification_node", "validate_request")
    builder.add_edge("prepare_search", "fetch_jobs")
    builder.add_conditional_edges(
        "fetch_jobs",
        route_after_fetch,
        {
            "normalize": "normalize",
            "__end__": END,
        },
    )
    builder.add_edge("normalize", "deduplicate")
    builder.add_edge("deduplicate", "analyze_market")
    builder.add_edge("analyze_market", "build_report")
    builder.add_edge("build_report", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_checkpointer)


checkpointer = MemorySaver()
graph: CompiledStateGraph = build_graph(checkpointer=checkpointer)
