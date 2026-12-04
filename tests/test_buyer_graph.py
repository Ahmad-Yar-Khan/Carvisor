"""The buyer graph end to end, with parse_request, route_by_intent, the LLM and MCP faked.

This tests the plumbing: each intent's path, the budget interrupt and resume, follow-up turns
on one thread, the verifier loop and its max-retry exit, and preference memory. It passes
before you write your parts and never calls them (they are replaced by fakes).

Run: python -m pytest tests/test_buyer_graph.py -q
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from agents.buyer import nodes
from agents.buyer.graph import build_graph
from agents.buyer.schemas import BuyerAnswer, RecommendedModel
from agents.common import mcp_client
from buyer_helpers import (CLEAN_ANSWER, FakeLLM, FakeMCP, L, fake_parse, fake_route_by_intent,
                           run)


@pytest.fixture
def world(monkeypatch):
    mcp = FakeMCP()
    llm = FakeLLM(CLEAN_ANSWER)
    parses = []

    async def parse_request(state):
        parses.append(nodes.latest_user_message(state))
        return {"request": fake_parse(nodes.latest_user_message(state), state.get("previous_request"))}

    monkeypatch.setattr(nodes, "parse_request", parse_request)
    monkeypatch.setattr(nodes, "route_by_intent", fake_route_by_intent)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    monkeypatch.setattr(mcp_client, "call_tool", mcp.call_tool)

    class World:
        pass
    w = World()
    w.mcp, w.llm, w.parses = mcp, llm, parses
    w.graph = build_graph()
    return w


def cfg(thread="t1", user_id=1):
    return {"configurable": {"thread_id": thread, "user_id": user_id}}


async def _turn(graph, payload, config):
    visited, interrupt = [], None
    async for update in graph.astream(payload, config, stream_mode="updates"):
        for node, value in update.items():
            if node == "__interrupt__":
                interrupt = value[0].value
            else:
                visited.append(node)
    return visited, interrupt, (await graph.aget_state(config)).values


def say(w, text, config=None):
    """One user turn. Returns (nodes visited, interrupt payload or None, state after)."""
    return run(_turn(w.graph, {"messages": [HumanMessage(text)]}, config or cfg()))


def answer(w, text, config=None):
    """Resume after an interrupt with the user's answer."""
    return run(_turn(w.graph, Command(resume=text), config or cfg()))


TAIL = ["gather_evidence", "compose_answer", "verify_grounding", "finish", "update_preferences"]
HEAD = ["start_turn", "load_preferences", "parse_request", "check_missing"]


# =========================================================================== intent paths
def test_recommend_path(world):
    visited, interrupt, state = say(world, "family car under 50 lakh in Lahore")
    assert interrupt is None
    assert visited == HEAD + ["shortlist_models"] + TAIL
    assert world.mcp.called("get_affordable_models") == [
        {"budget_max_pkr": 50 * L, "city": "Lahore", "limit": 15}]
    ev = state["evidence"]
    assert [s.evidence_id for s in ev.model_stats] == ["M1", "M2"]
    assert ev.no_note_models == ["Changan Alsvin"]            # Alsvin has no knowledge note
    assert {k.make for k in ev.knowledge} == {"Toyota"}        # only covered models get chunks
    assert state["final_answer"] and isinstance(state["messages"][-1], AIMessage)


def test_find_listings_path(world):
    visited, _, state = say(world, "show me Corolla listings under 50 lakh")
    assert visited == HEAD + ["find_listings"] + TAIL
    assert world.mcp.called("search_listings")[0] | {"limit": 5} == {
        "make": "Toyota", "model": "Corolla", "price_max": 50 * L, "limit": 5}
    assert not world.mcp.called("get_affordable_models")
    assert [x.listing_id for x in state["evidence"].listings] == ["LS-1"]
    # The listings found are the evidence: no second listing search per model.
    assert len(world.mcp.called("search_listings")) == 1


def test_compare_path(world):
    visited, _, state = say(world, "Corolla vs Civic for a family")
    assert visited == HEAD + ["compare_models"] + TAIL
    assert [a["model"] for a in world.mcp.called("get_price_stats")] == ["Corolla", "Civic"]
    assert [s.model for s in state["evidence"].model_stats] == ["Corolla", "Civic"]


def test_compare_keeps_a_model_without_market_data(world):
    _, _, state = say(world, "Corolla vs Alto for a family")
    assert [s.model for s in state["evidence"].model_stats] == ["Corolla"]
    assert any("Suzuki Alto" in g for g in state["evidence"].gaps)


def test_question_path(world):
    visited, _, state = say(world, "is the Alto good on fuel?")
    assert visited == HEAD + TAIL                              # no search branch
    assert not world.mcp.called("search_listings")             # questions skip listings
    searches = world.mcp.called("search_car_knowledge")
    assert {(a["make"], a["model"]) for a in searches} == {("Suzuki", "Alto")}
    assert state["evidence"].knowledge[0].content == "Fuel economy: No reliable source found."


def test_question_without_a_model_searches_all_notes(world):
    _, _, state = say(world, "which car keeps its value best?")
    assert world.mcp.called("search_car_knowledge")[0].get("make") is None
    assert state["evidence"].knowledge


# =========================================================================== missing budget
def test_missing_budget_interrupts_then_resumes(world):
    visited, interrupt, _ = say(world, "suggest a family car in Lahore")
    assert interrupt and "budget" in interrupt["question"].lower()
    # check_missing paused inside interrupt(), so it hasn't finished (no update yet).
    assert visited == HEAD[:-1] and not world.mcp.called("get_affordable_models")

    visited, interrupt, state = answer(world, "45 lakh")
    assert interrupt is None
    assert visited[:3] == ["check_missing", "parse_request", "check_missing"]
    assert world.parses == ["suggest a family car in Lahore", "45 lakh"]
    # The answer was parsed as a follow-up to the half-finished request: city kept.
    assert world.mcp.called("get_affordable_models")[0]["budget_max_pkr"] == 45 * L
    assert world.mcp.called("get_affordable_models")[0]["city"] == "Lahore"
    assert state["request"].intent == "recommend"


def test_saved_budget_means_no_question(world):
    world.mcp.prefs = {"budget_max_pkr": 42 * L}
    _, interrupt, _ = say(world, "suggest a family car in Lahore")
    assert interrupt is None
    assert world.mcp.called("get_affordable_models")[0]["budget_max_pkr"] == 42 * L


def test_no_budget_after_two_questions_gives_up_politely(world):
    say(world, "suggest a family car in Lahore")
    _, interrupt, _ = answer(world, "not sure")
    assert interrupt is not None                               # asked a second time
    visited, interrupt, state = answer(world, "no idea")
    assert interrupt is None and visited[-1] == "need_budget"
    assert "budget" in state["final_answer"]
    assert not world.mcp.called("get_affordable_models")


def test_questions_never_ask_for_a_budget(world):
    _, interrupt, _ = say(world, "Corolla vs Civic for a family")
    assert interrupt is None


# =========================================================================== follow-ups
def test_follow_up_reuses_the_previous_request(world):
    say(world, "family car under 50 lakh in Lahore")
    world.llm.by_schema["default"] = [CLEAN_ANSWER]
    _, _, state = say(world, "only automatics")
    second = world.mcp.called("get_affordable_models")[1]
    assert second == {"budget_max_pkr": 50 * L, "city": "Lahore", "transmission": "automatic",
                      "limit": 15}
    assert state["previous_request"].transmission is None and state["request"].transmission == "automatic"
    # Per-turn keys were reset; the chat kept both turns.
    assert state["retries"] == 0
    assert [type(m).__name__ for m in state["messages"]] == ["HumanMessage", "AIMessage"] * 2
    # Preferences are loaded once per thread, not every turn.
    assert len(world.mcp.called("get_preferences")) == 1


def test_threads_are_separate(world):
    say(world, "family car under 50 lakh in Lahore", cfg("a"))
    _, _, state = say(world, "is the Alto good on fuel?", cfg("b"))
    assert state["previous_request"] is None
    assert len(state["messages"]) == 2


# =========================================================================== verifier loop
GOOD = BuyerAnswer(
    answer_markdown="Two models fit your budget.\n\n"
                    "- **Toyota Corolla 2018**: median 41 lakh [M1]. Parts are easy to find [K1].\n",
    cited_evidence_ids=["M1", "K1"],
    recommended_models=[RecommendedModel(make="Toyota", model="Corolla", year=2018)])
BAD = BuyerAnswer(
    answer_markdown="Two models fit your budget.\n\n"
                    "- **Toyota Corolla 2018**: median 99 lakh [M1]. Parts are easy to find [K1].\n",
    cited_evidence_ids=["M1", "K1"],
    recommended_models=[RecommendedModel(make="Toyota", model="Corolla", year=2018)])


def test_verifier_retries_once_then_passes(world):
    world.llm.by_schema["default"] = [BAD, GOOD]
    visited, _, state = say(world, "family car under 50 lakh in Lahore")
    assert visited.count("compose_answer") == 2 and visited.count("verify_grounding") == 2
    assert "strip_ungrounded" not in visited
    assert state["retries"] == 1 and state["verification"].issues == []
    retry_prompt = "\n".join(str(m[1]) for m in world.llm.calls[1][1])
    assert "failed these checks" in retry_prompt and "99" in retry_prompt
    assert "99" not in state["final_answer"] and "41 lakh" in state["final_answer"]


def test_max_retries_strips_unverified_sentences(world):
    world.llm.by_schema["default"] = [BAD]   # always bad
    visited, _, state = say(world, "family car under 50 lakh in Lahore")
    assert visited.count("compose_answer") == 3                # first draft + 2 retries
    assert visited[-3:] == ["strip_ungrounded", "finish", "update_preferences"]
    assert state["retries"] == 2
    final = state["final_answer"]
    assert "99 lakh" not in final
    assert "Parts are easy to find [1]" in final               # the grounded sentence stays
    assert "couldn't be verified" in final


def test_citations_render_as_sources(world):
    world.llm.by_schema["default"] = [GOOD]
    _, _, state = say(world, "family car under 50 lakh in Lahore")
    final = state["final_answer"]
    assert "[M1]" not in final and "[K1]" not in final and "[1]" in final
    assert "Why the big three keep their value (Profit, 2023-05-01)" in final
    assert "2025 market snapshot, not live ads" in final


# =========================================================================== preferences
def test_durable_preferences_are_saved(world):
    world.mcp.prefs = {"cities": ["Karachi"]}
    _, _, state = say(world, "family car under 50 lakh in Lahore")
    saved = world.mcp.called("save_preferences")
    assert saved == [{"user_id": 1, "preferences": {"budget_max_pkr": 50 * L,
                                                     "cities": ["Lahore", "Karachi"]}}]
    assert state["preferences"]["budget_max_pkr"] == 50 * L


def test_unchanged_preferences_are_not_saved_again(world):
    say(world, "family car under 50 lakh in Lahore")
    say(world, "family car under 50 lakh in Lahore")
    assert len(world.mcp.called("save_preferences")) == 1


def test_questions_do_not_change_preferences(world):
    say(world, "is the Alto good on fuel?")
    assert not world.mcp.called("save_preferences")


def test_no_user_means_no_memory_calls(world):
    say(world, "family car under 50 lakh in Lahore", cfg(user_id=None))
    assert not world.mcp.called("get_preferences") and not world.mcp.called("save_preferences")


def test_failed_save_still_answers(world):
    world.mcp.fail.add("save_preferences")
    _, _, state = say(world, "family car under 50 lakh in Lahore")
    assert state["final_answer"]
