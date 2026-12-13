"""LangGraph workflow with MemorySaver, InMemoryStore, HITL, tool calling, broadening, and Send() batching."""

from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.agent.nodes import (
    analyze_batch_node,
    analyze_request_node,
    approve_plan_node,
    broaden_search_node,
    clarification_node,
    deduplicate_and_check_node,
    execute_tools_node,
    fetch_agent_node,
    initialize_node,
    merge_and_analyze_node,
    plan_search_node,
    route_after_clarification,
    route_after_deduplicate,
    route_after_plan,
    route_after_validation,
    validate_request_node,
    write_brief_node,
)
from app.agent.state import AgentState


def build_graph(
    checkpointer: Optional[BaseCheckpointSaver[str]] = None,
    store: Optional[BaseStore] = None,
) -> CompiledStateGraph:
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("initialize", initialize_node)
    builder.add_node("analyze_request", analyze_request_node)
    builder.add_node("validate_request", validate_request_node)
    builder.add_node("clarification_node", clarification_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_agent", fetch_agent_node)
    builder.add_node("execute_tools", execute_tools_node)
    builder.add_node("deduplicate_and_check", deduplicate_and_check_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("merge_and_analyze", merge_and_analyze_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "initialize")
    builder.add_edge("initialize", "analyze_request")
    builder.add_edge("analyze_request", "validate_request")

    # Conditional Edge #1: Request clear?
    builder.add_conditional_edges(
        "validate_request",
        route_after_validation,
        {
            "clarification_node": "clarification_node",
            "plan_search": "plan_search",
            "__end__": END,
        },
    )
    builder.add_conditional_edges(
        "clarification_node",
        route_after_clarification,
        {
            "analyze_request": "analyze_request",
            "validate_request": "validate_request",
        },
    )

    # Optional 2nd HITL pause for SearchPlan approval
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {
            "approve_plan": "approve_plan",
            "fetch_agent": "fetch_agent",
        },
    )
    builder.add_edge("approve_plan", "fetch_agent")

    # Real LLM tool calling + bounded execution + single deduplication
    builder.add_edge("fetch_agent", "execute_tools")
    builder.add_edge("execute_tools", "deduplicate_and_check")

    # Conditional Edge #2 (MUST HAVE): Enough postings? -> broaden (max 2) or Send() parallel batch fan-out
    builder.add_conditional_edges(
        "deduplicate_and_check",
        route_after_deduplicate,
        {
            "broaden_search": "broaden_search",
            "analyze_batch": "analyze_batch",
            "merge_and_analyze": "merge_and_analyze",
            "__end__": END,
        },
    )
    builder.add_edge("broaden_search", "fetch_agent")

    # Parallel batch fan-in -> deterministic merge -> brief synthesis
    builder.add_edge("analyze_batch", "merge_and_analyze")
    builder.add_edge("merge_and_analyze", "write_brief")
    builder.add_edge("write_brief", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    active_store = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=active_checkpointer, store=active_store)


checkpointer = MemorySaver()
memory_store = InMemoryStore()
graph: CompiledStateGraph = build_graph(checkpointer=checkpointer, store=memory_store)
