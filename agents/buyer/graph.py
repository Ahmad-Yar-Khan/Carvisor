r"""The buyer agent's graph.

    START -> start_turn -> load_preferences -> parse_request -> check_missing
    check_missing --(asked for a budget: re-parse)------------> parse_request
                  --(recommend, still no budget)--------------> need_budget -> END
                  --(route_by_intent: recommend)--------------> shortlist_models --\
                  --(route_by_intent: find_listings)----------> find_listings -----+-> gather_evidence
                  --(route_by_intent: compare)----------------> compare_models ----/
                  --(route_by_intent: question)---------------------------------------> gather_evidence
    gather_evidence -> compose_answer -> verify_grounding
    verify_grounding --(issues, retries left)--> compose_answer        (the reflection loop)
                     --(issues, no retries)----> strip_ungrounded -> finish
                     --(clean)-----------------> finish
    finish -> update_preferences -> END

One thread = one conversation. Every message is a new run on the same thread_id:

    graph = build_graph()
    config = {"configurable": {"thread_id": "chat-1", "user_id": 1}}
    out = await graph.ainvoke({"messages": [HumanMessage("family car under 35 lakh")]}, config)
    if "__interrupt__" in out:                     # check_missing asked for the budget
        out = await graph.ainvoke(Command(resume="35 lakh"), config)
    print(out["final_answer"])
    out = await graph.ainvoke({"messages": [HumanMessage("only automatics")]}, config)
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agents.buyer import nodes
from agents.buyer.schemas import STATE_TYPES
from agents.buyer.state import BuyerState


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Wire the nodes into a compiled graph. Nodes are looked up on the `nodes` module
    when this runs, so tests can monkeypatch them before calling build_graph()."""
    g = StateGraph(BuyerState)

    for name in ("start_turn", "load_preferences", "parse_request", "check_missing",
                 "need_budget", "shortlist_models", "find_listings", "compare_models",
                 "gather_evidence", "compose_answer", "verify_grounding", "strip_ungrounded",
                 "finish", "update_preferences"):
        g.add_node(name, getattr(nodes, name))

    # Every turn starts by clearing the last turn's working keys (evidence, draft, retries);
    # the chat, the preferences and the last request survive in the checkpoint.
    g.add_edge(START, "start_turn")

    # Preferences are loaded once per thread (the node is a no-op once they're in state),
    # before parsing, so parse_request can use them.
    g.add_edge("start_turn", "load_preferences")
    g.add_edge("load_preferences", "parse_request")

    # Whatever the LLM extracted is checked before anything uses it.
    g.add_edge("parse_request", "check_missing")

    # The main conditional edge. route_after_check handles the two special cases (just
    # asked for a budget -> parse the answer; recommend with no budget after asking twice
    # -> give up politely) and otherwise returns route_by_intent(state). The mapping lists
    # every node name the router may return; LangGraph rejects any other value and uses
    # the mapping to draw the graph.
    g.add_conditional_edges("check_missing", nodes.route_after_check, {
        "parse_request": "parse_request",        # loop: re-parse with the user's answer
        "need_budget": "need_budget",
        "shortlist_models": "shortlist_models",  # intent recommend
        "find_listings": "find_listings",        # intent find_listings
        "compare_models": "compare_models",      # intent compare
        "gather_evidence": "gather_evidence",    # intent question (and the safe default)
    })

    # No budget, no recommendation: need_budget says so and the turn ends.
    g.add_edge("need_budget", END)

    # The three search branches each produce candidates; evidence gathering is shared.
    g.add_edge("shortlist_models", "gather_evidence")
    g.add_edge("find_listings", "gather_evidence")
    g.add_edge("compare_models", "gather_evidence")

    # The LLM writes only after all evidence is in, and every draft is verified.
    g.add_edge("gather_evidence", "compose_answer")
    g.add_edge("compose_answer", "verify_grounding")

    # The reflection loop. A cycle back to compose_answer (with the issues as feedback)
    # while retries < MAX_RETRIES; after that, strip what can't be verified. The retries
    # counter in state is what makes this loop finite.
    g.add_conditional_edges("verify_grounding", nodes.route_after_verify, {
        "compose_answer": "compose_answer",
        "strip_ungrounded": "strip_ungrounded",
        "finish": "finish",
    })
    g.add_edge("strip_ungrounded", "finish")

    # The answer is final; then remember durable preferences for the next conversation.
    g.add_edge("finish", "update_preferences")
    g.add_edge("update_preferences", END)

    # The checkpointer holds the thread between turns and between interrupt and resume.
    # MemorySaver lives in this process only; the supervisor (Phase 2) switches to
    # Postgres so a chat survives restarts.
    return g.compile(checkpointer=checkpointer or MemorySaver(serde=serializer()))


def serializer() -> JsonPlusSerializer:
    """Checkpoint serializer that may rebuild our state types (and LangChain messages)."""
    return JsonPlusSerializer(allowed_msgpack_modules=[
        (t.__module__, t.__name__) for t in (*STATE_TYPES, HumanMessage, AIMessage)])
