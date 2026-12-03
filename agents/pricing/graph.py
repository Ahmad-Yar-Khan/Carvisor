r"""The pricing agent's graph: which node runs after which.

    START
      -> parse_specs -> check_missing --(something missing: ask, then re-parse)--> parse_specs
                                      \--(all there)--> fetch_comparables
      fetch_comparables --(has comparables)--> compute_range -> write_report
                        \--(none found)------------------------> write_report
      write_report -> save_report -> END

Build it with build_graph(); run it with an initial state and a config that names a thread:

    graph = build_graph()
    config = {"configurable": {"thread_id": "abc", "user_id": 1}}
    result = await graph.ainvoke({"user_input": "2018 Corolla GLi Lahore"}, config)
    if "__interrupt__" in result:            # paused in check_missing, waiting for an answer
        result = await graph.ainvoke(Command(resume="85000 km"), config)
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from agents.pricing import nodes
from agents.pricing.schemas import CarSpecs, PriceRange
from agents.pricing.state import PricingState


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Wire the six nodes into a compiled graph.

    Nodes are looked up on the `nodes` module when this runs, so tests can monkeypatch
    nodes.parse_specs etc. before calling build_graph().
    """
    g = StateGraph(PricingState)

    g.add_node("parse_specs", nodes.parse_specs)
    g.add_node("check_missing", nodes.check_missing)
    g.add_node("fetch_comparables", nodes.fetch_comparables)
    g.add_node("compute_range", nodes.compute_range)
    g.add_node("write_report", nodes.write_report)
    g.add_node("save_report", nodes.save_report)

    # Entry point: every run starts by reading the user's words.
    g.add_edge(START, "parse_specs")

    # Always validate what the LLM extracted before using it.
    g.add_edge("parse_specs", "check_missing")

    # Conditional edge, and the graph's only loop. If check_missing had to ask the user,
    # it appended the answer to user_input, so go back and parse the whole text again.
    # Otherwise the specs are complete. The dict maps the router's return values to nodes;
    # it also tells LangGraph (and the graph diagram) which edges are possible.
    g.add_conditional_edges("check_missing", nodes.route_after_check,
                            {"parse_specs": "parse_specs",
                             "fetch_comparables": "fetch_comparables"})

    # Conditional edge: with no comparables there is nothing to compute, so skip straight
    # to write_report, which then explains that the market data has no matches.
    g.add_conditional_edges("fetch_comparables", nodes.route_after_fetch,
                            {"compute_range": "compute_range",
                             "write_report": "write_report"})

    # The numbers are done; let the LLM explain them.
    g.add_edge("compute_range", "write_report")

    # Every finished report is saved (a low-risk write, no approval needed), then we stop.
    g.add_edge("write_report", "save_report")
    g.add_edge("save_report", END)

    # A checkpointer is required for interrupt(): the paused state must be stored somewhere
    # so Command(resume=...) can continue it. MemorySaver keeps it in this process only;
    # Phase 2's supervisor switches to the Postgres checkpointer so threads survive restarts.
    return g.compile(checkpointer=checkpointer or MemorySaver(serde=serializer()))


def serializer() -> JsonPlusSerializer:
    """Checkpoint serializer that may rebuild our Pydantic state types, and only those.

    Checkpoints are bytes; reading one back means constructing Python objects named inside
    it. LangGraph is moving to "only types you allow" so a tampered checkpoint can't make
    it build arbitrary classes. Add new state types here, or resuming warns (later: fails).
    """
    return JsonPlusSerializer(allowed_msgpack_modules=[
        (t.__module__, t.__name__) for t in (CarSpecs, PriceRange)])
