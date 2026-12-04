"""Single buyer nodes with fakes: check_missing, the search branches, gather_evidence,
compose_answer's prompt and preference_update. No LLM, no database.

Run: python -m pytest tests/test_buyer_nodes.py -q
"""

import json

import pytest
from langchain_core.messages import HumanMessage

from agents.buyer import nodes
from agents.buyer.schemas import BuyerAnswer, BuyerRequest, Issue, MakeModel, Verification
from agents.common import mcp_client
from buyer_helpers import CLEAN_ANSWER, FakeLLM, FakeMCP, L, prompt_text, run


@pytest.fixture
def mcp(monkeypatch):
    fake = FakeMCP()
    monkeypatch.setattr(mcp_client, "call_tool", fake.call_tool)
    return fake


def st(req, **extra):
    return {"messages": [HumanMessage("hi")], "request": req, **extra}


# =========================================================================== check_missing
def test_complete_request_passes_through():
    req = BuyerRequest(intent="recommend", budget_max_pkr=35 * L)
    assert nodes.check_missing(st(req)) == {"missing_fields": []}


@pytest.mark.parametrize("intent", ["compare", "question"])
def test_only_recommend_and_find_listings_need_a_budget(intent):
    assert nodes.check_missing(st(BuyerRequest(intent=intent))) == {"missing_fields": []}


def test_saved_budget_fills_the_request():
    out = nodes.check_missing(st(BuyerRequest(intent="find_listings"),
                                 preferences={"budget_max_pkr": 30 * L}))
    assert out["request"].budget_max_pkr == 30 * L and out["missing_fields"] == []


def test_find_listings_goes_ahead_without_a_budget_after_asking_twice(monkeypatch):
    state = st(BuyerRequest(intent="find_listings"), asks=2, missing_fields=[])
    assert nodes.check_missing(state) == {"missing_fields": []}
    monkeypatch.setattr(nodes, "route_by_intent", lambda s: "find_listings")
    assert nodes.route_after_check(state) == "find_listings"


def test_recommend_without_a_budget_after_asking_twice_stops(monkeypatch):
    state = st(BuyerRequest(intent="recommend"), asks=2, missing_fields=[])
    assert nodes.check_missing(state) == {"missing_fields": []}
    assert nodes.route_after_check(state) == "need_budget"


# =========================================================================== branches
def test_shortlist_prefers_named_models_then_notes(mcp):
    mcp.affordable = [
        {"make": "Changan", "model": "Alsvin", "newest_affordable_year": 2022, "median_pkr": 40 * L,
         "median_lakh": 40.0, "listing_count": 60, "has_knowledge_note": False},
        {"make": "Toyota", "model": "Corolla", "newest_affordable_year": 2018, "median_pkr": 41 * L,
         "median_lakh": 41.0, "listing_count": 50, "has_knowledge_note": True},
        {"make": "Suzuki", "model": "Swift", "newest_affordable_year": 2019, "median_pkr": 33 * L,
         "median_lakh": 33.0, "listing_count": 10, "has_knowledge_note": False},
    ]
    req = BuyerRequest(intent="recommend", budget_max_pkr=45 * L,
                       makes_models=[MakeModel(make="Suzuki", model="Swift")])
    out = run(nodes.shortlist_models(st(req)))
    assert [c["model"] for c in out["candidates"]] == ["Swift", "Corolla", "Alsvin"]


def test_shortlist_boosts_models_whose_notes_match_a_priority(mcp):
    mcp.affordable = [
        {"make": m, "model": n, "newest_affordable_year": 2018, "median_pkr": 30 * L,
         "median_lakh": 30.0, "listing_count": c, "has_knowledge_note": True}
        for m, n, c in [("Toyota", "Corolla", 90), ("Honda", "Civic", 80), ("Suzuki", "Alto", 70)]]

    mcp.search_car_knowledge = lambda **kw: {"results": [
        {"make": "Suzuki", "model": "Alto", "content": "Very good on fuel."},
        {"make": "Honda", "model": "Civic", "content": "Fuel economy: No reliable source found."}]}
    req = BuyerRequest(intent="recommend", budget_max_pkr=45 * L, priorities=["fuel_economy"])
    out = run(nodes.shortlist_models(st(req)))
    # Alto's note matched; Civic's "No reliable source found" doesn't count.
    assert [c["model"] for c in out["candidates"]] == ["Alto", "Corolla", "Civic"]


def test_shortlist_survives_a_tool_failure(mcp):
    mcp.fail.add("get_affordable_models")
    out = run(nodes.shortlist_models(st(BuyerRequest(intent="recommend", budget_max_pkr=45 * L))))
    assert out == {"candidates": []}


def test_find_listings_merges_searches_cheapest_first(mcp):
    req = BuyerRequest(intent="find_listings", budget_max_pkr=50 * L,
                       makes_models=[MakeModel(make="Honda", model="Civic"),
                                     MakeModel(make="Toyota", model="Corolla")])
    out = run(nodes.find_listings(st(req)))
    assert [c["model"] for c in out["candidates"]] == ["Corolla", "Civic"]   # 39 lakh, then 44
    assert [len(c["listings"]) for c in out["candidates"]] == [1, 1]


# =========================================================================== gather_evidence
def test_evidence_ids_are_stable_and_chunks_deduplicated(mcp):
    req = BuyerRequest(intent="recommend", budget_max_pkr=50 * L,
                       priorities=["parts_availability", "resale"])
    mcp.search_car_knowledge = lambda **kw: {"results": [
        {"id": "car/toyota-corolla#ownership-1", "make": "Toyota", "model": "Corolla",
         "section": "Ownership", "content": "Parts are easy to find [S3]; resale is strong [S7].",
         "sources": [{"id": "S3", "title": "T", "publisher": "P", "date": None}]}]}
    candidates = run(nodes.shortlist_models(st(req)))["candidates"]
    ev = run(nodes.gather_evidence(st(req, candidates=candidates)))["evidence"]
    assert [s.evidence_id for s in ev.model_stats] == ["M1", "M2"]
    assert [x.evidence_id for x in ev.listings] == ["L1", "L2"]
    assert len(ev.knowledge) == 1                                    # same chunk, two priorities
    k = ev.knowledge[0]
    assert k.evidence_id == "K1" and k.topic == "parts_availability, resale"
    assert k.content == "Parts are easy to find; resale is strong."  # [S3] markers removed
    assert k.sources[0].title == "T"


def test_no_note_and_gaps_are_recorded(mcp):
    req = BuyerRequest(intent="question", question_text="is it good on fuel?",
                       makes_models=[MakeModel(make="Suzuki", model="Alto"),
                                     MakeModel(make="Changan", model="Alsvin")],
                       priorities=["fuel_economy"])
    mcp.search_car_knowledge = lambda **kw: {"results": []}
    ev = run(nodes.gather_evidence(st(req)))["evidence"]
    assert ev.no_note_models == ["Changan Alsvin"]
    assert "no knowledge-base text on fuel economy for Suzuki Alto" in ev.gaps


def test_knowledge_server_down_is_a_gap_not_a_crash(mcp):
    mcp.fail.add("list_covered_models")
    req = BuyerRequest(intent="question", makes_models=[MakeModel(make="Toyota", model="Corolla")])
    ev = run(nodes.gather_evidence(st(req)))["evidence"]
    assert ev.knowledge == [] and ev.no_note_models == []
    assert "the knowledge base could not be reached" in ev.gaps


def test_listing_evidence_has_no_description(mcp):
    mcp.listings[0]["description"] = "Synthetic: first owner, never accidented."
    req = BuyerRequest(intent="find_listings", budget_max_pkr=50 * L)
    candidates = run(nodes.find_listings(st(req)))["candidates"]
    ev = run(nodes.gather_evidence(st(req, candidates=candidates)))["evidence"]
    assert "never accidented" not in json.dumps(nodes.evidence_payload(ev))


# =========================================================================== compose_answer
def test_compose_prompt_has_evidence_but_not_sources(mcp, monkeypatch):
    llm = FakeLLM(CLEAN_ANSWER)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    req = BuyerRequest(intent="recommend", budget_max_pkr=50 * L)
    candidates = run(nodes.shortlist_models(st(req)))["candidates"]
    ev = run(nodes.gather_evidence(st(req, candidates=candidates)))["evidence"]
    out = run(nodes.compose_answer(st(req, evidence=ev)))
    assert out == {"draft_answer": CLEAN_ANSWER, "retries": 0}
    text = prompt_text(llm.calls[0][1])
    assert "Every number you write" in text and '"evidence_id": "M1"' in text
    assert "Why the big three" not in text and "car/toyota-corolla" not in text


def test_compose_retry_sends_the_draft_and_the_issues(monkeypatch):
    llm = FakeLLM(CLEAN_ANSWER)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    draft = BuyerAnswer(answer_markdown="The Corolla costs 99 lakh [M1].")
    v = Verification(issues=[Issue(kind="number", detail="number(s) 99 are not in the evidence",
                                   sentence="The Corolla costs 99 lakh [M1].")])
    out = run(nodes.compose_answer(st(BuyerRequest(intent="recommend"), draft_answer=draft,
                                      verification=v, retries=1)))
    assert out["retries"] == 2
    msgs = llm.calls[0][1]
    assert msgs[-2] == ("ai", "The Corolla costs 99 lakh [M1].")
    assert "99 are not in the evidence" in msgs[-1][1]


def test_compose_survives_an_unparseable_reply(monkeypatch):
    monkeypatch.setattr(nodes, "get_llm", lambda: FakeLLM(None))
    out = run(nodes.compose_answer(st(BuyerRequest(intent="question"))))
    assert "couldn't put an answer together" in out["draft_answer"].answer_markdown


# =========================================================================== preferences
def test_preference_update_only_changes():
    req = BuyerRequest(intent="recommend", budget_max_pkr=35 * L, city="Lahore",
                       transmission="automatic", body_type="Sedan", priorities=["resale"])
    saved = {"budget_max_pkr": 35 * L, "cities": ["Karachi", "Lahore"], "transmission": "automatic"}
    assert nodes.preference_update(req, saved) == {
        "cities": ["Lahore", "Karachi"], "body_types": ["Sedan"], "priorities": ["resale"]}
    assert nodes.preference_update(req, {**saved, "cities": ["Lahore"], "body_types": ["sedan"],
                                         "priorities": ["resale"]}) == {}


def test_preference_update_ignores_questions():
    assert nodes.preference_update(BuyerRequest(intent="question", city="Lahore"), {}) == {}
