"""Stage 3 LangGraph workflow assembly with MemorySaver checkpointing and HITL loop."""

from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.nodes import (
    analyze_request_node,
    clarification_node,
    initialize_node,
    prepare_search_node,
    route_after_validation,
    validate_request_node,
)
from app.agent.state import AgentState


def build_graph(
    checkpointer: Optional[BaseCheckpointSaver[str]] = None,
) -> CompiledStateGraph:
    """Build and compile the Stage 3 Talent Market Scout StateGraph with checkpointing.

    Note:
        The default in-memory checkpointer (`MemorySaver`) persists thread state
        across separate invocations in the same Python process, and does not
        survive process restarts.
    """
    builder = StateGraph(AgentState)

    builder.add_node("initialize", initialize_node)
    builder.add_node("analyze_request", analyze_request_node)
    builder.add_node("validate_request", validate_request_node)
    builder.add_node("clarification_node", clarification_node)
    builder.add_node("prepare_search", prepare_search_node)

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
    builder.add_edge("prepare_search", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=active_checkpointer)


checkpointer = MemorySaver()
graph: CompiledStateGraph = build_graph(checkpointer=checkpointer)
