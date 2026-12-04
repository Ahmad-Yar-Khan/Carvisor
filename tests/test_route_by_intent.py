"""route_by_intent (agents/buyer/nodes.py): request.intent -> the next node's name.

These tests FAIL until you write route_by_intent. No LLM, no database.

Run: python -m pytest tests/test_route_by_intent.py -q
"""

import copy

import pytest

from agents.buyer import nodes
from agents.buyer.graph import build_graph
from agents.buyer.schemas import BuyerRequest

L = 100_000


@pytest.mark.parametrize("intent,node", [
    ("recommend", "shortlist_models"),
    ("find_listings", "find_listings"),
    ("compare", "compare_models"),
    ("question", "gather_evidence"),
])
def test_each_intent_goes_to_its_node(intent, node):
    assert nodes.route_by_intent({"request": BuyerRequest(intent=intent)}) == node


def test_no_request_is_treated_as_a_question():
    assert nodes.route_by_intent({}) == "gather_evidence"
    assert nodes.route_by_intent({"request": None}) == "gather_evidence"


def test_unknown_intent_falls_back_to_question(caplog):
    # model_construct skips validation: the way a bad value could slip in.
    bad = BuyerRequest.model_construct(intent="buy_a_plane")
    with caplog.at_level("WARNING", logger="mandi.buyer"):
        assert nodes.route_by_intent({"request": bad}) == "gather_evidence"
    assert "buy_a_plane" in caplog.text   # the warning names the bad intent


def test_every_return_value_is_a_node_in_the_graph():
    graph_nodes = set(build_graph().get_graph().nodes)
    for intent in ("recommend", "find_listings", "compare", "question", "nonsense"):
        req = BuyerRequest.model_construct(intent=intent)
        assert nodes.route_by_intent({"request": req}) in graph_nodes


def test_router_does_not_change_the_state():
    state = {"request": BuyerRequest(intent="recommend", budget_max_pkr=35 * L), "retries": 0}
    before = copy.deepcopy(state)
    nodes.route_by_intent(state)
    assert state == before


def test_route_after_check_uses_it_for_a_complete_request():
    state = {"request": BuyerRequest(intent="compare"), "missing_fields": []}
    assert nodes.route_after_check(state) == "compare_models"
    state = {"request": BuyerRequest(intent="recommend", budget_max_pkr=35 * L)}
    assert nodes.route_after_check(state) == "shortlist_models"
