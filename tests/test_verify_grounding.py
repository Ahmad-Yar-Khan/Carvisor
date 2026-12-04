"""verify_grounding and friends (agents/buyer/nodes.py): the deterministic grounding checks,
the reflection-loop router, stripping unverified sentences and rendering citations.
No LLM, no database.

Run: python -m pytest tests/test_verify_grounding.py -q
"""

import pytest

from agents.buyer import nodes
from agents.buyer.schemas import (BuyerAnswer, BuyerRequest, Evidence, Issue, KnowledgeEvidence,
                                  ListingEvidence, ModelStats, RecommendedModel, Source, Verification)

L = 100_000

EV = Evidence(
    model_stats=[
        ModelStats(evidence_id="M1", make="Toyota", model="Corolla", tool="get_affordable_models",
                   year=2018, listing_count=120, median_pkr=4_750_000, median_lakh=47.5),
        ModelStats(evidence_id="M2", make="Honda", model="City", tool="get_affordable_models",
                   year=2019, listing_count=80, median_pkr=4_200_000, median_lakh=42.0),
    ],
    listings=[ListingEvidence(evidence_id="L1", listing_id="LS-1", make="Toyota", model="Corolla",
                              title="2018 Toyota Corolla GLi", year=2018, mileage_km=85_000,
                              city="Lahore", transmission="manual", price_pkr=4_600_000,
                              price_lakh=46.0)],
    knowledge=[
        KnowledgeEvidence(evidence_id="K1", chunk_id="car/toyota-corolla#ownership-1",
                          make="Toyota", model="Corolla", section="Ownership",
                          content="Parts are easy to find and resale is strong.",
                          sources=[Source(id="S7", title="Why the big three keep their value",
                                          publisher="Profit", date="2023-05-01")]),
        KnowledgeEvidence(evidence_id="K2", chunk_id="car/honda-city#weaknesses-1",
                          make="Honda", model="City", section="Weaknesses and common issues",
                          content="Some owners report a weak air conditioner.",
                          sources=[Source(title="Honda City", publisher="Wikipedia", date=None)]),
    ])
REQ = BuyerRequest(intent="recommend", budget_max_pkr=50 * L, city="Lahore")

CLEAN_TEXT = """Two models fit your 50 lakh budget in Lahore.

- **Toyota Corolla 2018**: median 47.5 lakh across 120 listings [M1]. Parts are easy to find [K1].
- **Honda City 2019**: median 42 lakh [M2]. Some owners report a weak air conditioner [K2].
- One 2018 Corolla GLi with 85,000 km was listed in Lahore for 46 lakh [L1].

I couldn't find a reliable source on fuel economy for the City.
Prices are from the 2025 market snapshot, not live ads."""


def answer(text=CLEAN_TEXT, recs=(("Toyota", "Corolla", 2018), ("Honda", "City", 2019)), cited=None):
    return BuyerAnswer(answer_markdown=text,
                       cited_evidence_ids=cited if cited is not None else nodes.cited_ids(text),
                       recommended_models=[RecommendedModel(make=a, model=b, year=y) for a, b, y in recs])


def check(text=CLEAN_TEXT, req=REQ, ev=EV, **kw):
    return nodes.check_grounding(answer(text, **kw), ev, req)


def kinds(v):
    return [i.kind for i in v.issues]


# =========================================================================== clean
def test_clean_answer_passes():
    v = check()
    assert v.issues == []
    # 4, not 5: "Some owners report a weak air conditioner [K2]." names no model and uses
    # no claim word, so the heuristic doesn't count it (a documented limit; it is cited anyway).
    assert v.factual_sentences == 4 and v.cited_sentences == 4
    assert v.citation_coverage == 1.0


# =========================================================================== numbers
def test_number_not_in_evidence_is_flagged():
    v = check(CLEAN_TEXT.replace("47.5 lakh", "45.9 lakh"))
    assert kinds(v) == ["number"]
    assert "45.9" in v.issues[0].detail and "45.9 lakh" in v.issues[0].sentence


@pytest.mark.parametrize("written", ["47.5 lakh", "47.50 lakh", "PKR 4,750,000", "Rs 4750000",
                                     "4.75 million"])
def test_formatting_differences_are_tolerated(written):
    assert check(CLEAN_TEXT.replace("47.5 lakh", written)).issues == []


def test_budget_in_crore_is_tolerated():
    req = REQ.model_copy(update={"budget_max_pkr": 12_000_000})
    text = "Your 1.2 crore budget covers both [M1][M2]."
    assert nodes.check_grounding(answer(text, recs=()), EV, req).issues == []


def test_rounding_is_not_formatting():
    ev = EV.model_copy(deep=True)
    ev.model_stats[0].median_pkr, ev.model_stats[0].median_lakh = 4_753_000, 47.53
    v = check(ev=ev)
    assert kinds(v) == ["number"] and "47.5" in v.issues[0].detail


def test_list_markers_and_citation_ids_are_not_numbers():
    text = "1. **Toyota Corolla**: parts are easy to find [K1].\n2. **Honda City**: see [K2, M2]."
    assert check(text).issues == []


def test_numbers_from_the_users_message_are_allowed():
    v = nodes.check_grounding(answer("You asked about cars under 38 lakh.", recs=()), EV, REQ,
                              user_text="anything under 38 lakh?")
    assert v.issues == []


# =========================================================================== citations
def test_unknown_citation_is_flagged():
    v = check(CLEAN_TEXT.replace("[K2]", "[K9]"))
    assert "citation" in kinds(v)
    assert any("K9" in i.detail and i.sentence for i in v.issues)


def test_unknown_id_in_cited_list_is_flagged():
    v = check(cited=["M1", "K1", "K7"])
    assert kinds(v) == ["citation"] and "K7" in v.issues[0].detail and v.issues[0].sentence is None


def test_a_notes_own_source_markers_are_not_evidence_ids():
    v = check(CLEAN_TEXT.replace("[K1]", "[S7]"))
    assert "citation" in kinds(v)


# =========================================================================== budget
def test_over_budget_model_is_flagged():
    v = check(req=REQ.model_copy(update={"budget_max_pkr": 45 * L}))
    budget = [i for i in v.issues if i.kind == "budget"]
    assert [i.model for i in budget] == ["Toyota Corolla"]   # 47.5 > 45; City's 42 fits
    # 50 lakh in the text is no longer the budget, but it is still... not in the evidence.
    assert "number" in kinds(v)


def test_model_without_price_evidence_is_flagged():
    v = check(recs=(("Toyota", "Corolla", 2018), ("Suzuki", "Alto", None)))
    assert [(i.kind, i.model) for i in v.issues] == [("budget", "Suzuki Alto")]


def test_listing_price_counts_as_budget_evidence():
    ev = Evidence(listings=EV.listings)
    text = "One 2018 Corolla GLi with 85,000 km was listed in Lahore for 46 lakh [L1]."
    assert nodes.check_grounding(answer(text, recs=(("Toyota", "Corolla", None),)), ev, REQ).issues == []


def test_no_budget_means_no_budget_check():
    req = BuyerRequest(intent="compare")
    v = nodes.check_grounding(answer(recs=(("Suzuki", "Alto", None),)), EV, req)
    assert "budget" not in kinds(v)


# =========================================================================== uncited claims
def test_uncited_claim_is_flagged():
    v = check(CLEAN_TEXT + "\nThe Corolla is very reliable.")
    assert kinds(v) == ["uncited_claim"] and v.issues[0].sentence == "The Corolla is very reliable."
    assert v.cited_sentences == v.factual_sentences - 1


def test_claim_word_without_model_name_needs_a_citation():
    assert kinds(check("Resale is strong for the big brands.", recs=())) == ["uncited_claim"]


@pytest.mark.parametrize("sentence", [
    "I couldn't find a reliable source on safety for the Corolla.",
    "The knowledge base has no note on the Changan Alsvin, so I can't give pros and cons.",
    "Prices are from the 2025 market snapshot, not live ads.",
    "Do you want automatics only?",
    "Buy from a trusted seller in your city.",            # "city", not the Honda City
])
def test_non_claims_need_no_citation(sentence):
    assert check(sentence, recs=()).issues == []


# =========================================================================== node and router
def test_verify_node_stores_the_result():
    state = {"draft_answer": answer(CLEAN_TEXT + "\nThe Corolla is very reliable."),
             "evidence": EV, "request": REQ, "messages": []}
    v = nodes.verify_grounding(state)["verification"]
    assert kinds(v) == ["uncited_claim"]


@pytest.mark.parametrize("issues,retries,expected", [
    ([], 0, "finish"),
    ([Issue(kind="number", detail="x")], 0, "compose_answer"),
    ([Issue(kind="number", detail="x")], 1, "compose_answer"),
    ([Issue(kind="number", detail="x")], 2, "strip_ungrounded"),
])
def test_route_after_verify(issues, retries, expected):
    state = {"verification": Verification(issues=issues), "retries": retries}
    assert nodes.route_after_verify(state) == expected


# =========================================================================== strip and render
def test_strip_removes_offending_sentences_and_adds_a_note():
    text = CLEAN_TEXT.replace("47.5 lakh", "45.9 lakh") + "\nThe Corolla is very reliable."
    a = answer(text)
    stripped = nodes.strip_unverified(a, nodes.check_grounding(a, EV, REQ))
    out = stripped.answer_markdown
    assert "45.9" not in out and "very reliable" not in out
    # The bold label was part of the failing sentence, so it goes too; the bullet's second
    # sentence stays.
    assert "- Parts are easy to find [K1]." in out
    assert "Some owners report a weak air conditioner [K2]." in out
    assert out.endswith(nodes.UNVERIFIED_NOTE)
    assert nodes.check_grounding(stripped, EV, REQ).issues == []


def test_strip_drops_over_budget_models():
    a = answer()
    v = nodes.check_grounding(a, EV, REQ.model_copy(update={"budget_max_pkr": 45 * L}))
    out = nodes.strip_unverified(a, v)
    assert "Corolla" not in out.answer_markdown and "Honda City" in out.answer_markdown
    assert [m.model for m in out.recommended_models] == ["City"]
    assert "M1" not in out.cited_evidence_ids


def test_strip_everything_leaves_a_message():
    a = answer("The Corolla is very reliable.", recs=())
    out = nodes.strip_unverified(a, nodes.check_grounding(a, EV, REQ))
    assert "couldn't put together an answer" in out.answer_markdown


def test_render_turns_ids_into_sources():
    out = nodes.render_answer(answer(), EV)
    assert "[K1]" not in out and "[M1]" not in out and "[L1]" not in out
    assert "Parts are easy to find [1]." in out and "air conditioner [2]." in out
    assert "[1] Mandi AI note on the Toyota Corolla, Ownership: Why the big three keep their value (Profit, 2023-05-01)" in out
    assert "[2] Mandi AI note on the Honda City, Weaknesses and common issues: Honda City (Wikipedia, undated)" in out
    assert "2025 market snapshot, not live ads" in out.split("**Sources**")[1]


def test_render_numbers_repeated_citations_once():
    a = answer("Parts are easy to find [K1]. Resale is strong [K1]. Owners report a weak AC [K2].", recs=())
    out = nodes.render_answer(a, EV)
    assert out.count("[1]") == 3 and out.count("[2]") == 2   # 2 in the text + 1 in Sources, etc.
