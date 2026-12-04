"""parse_request (agents/buyer/nodes.py): the latest user message -> BuyerRequest.

Two kinds of test:
- Unit tests with a fake LLM (no key, no quota): what parse_request sends to the model, what
  it does with the reply, and the invented-budget guard. They FAIL until you write it.
- @pytest.mark.integration: real Gemini calls (about 17 requests), checking money formats,
  Roman Urdu and Urdu, follow-ups and requests without a budget. Skipped unless selected:

    python -m pytest tests/test_parse_request.py -q                    # unit tests
    python -m pytest tests/test_parse_request.py -q -m integration     # real API
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents.buyer import nodes
from agents.buyer.schemas import BuyerRequest
from buyer_helpers import FakeLLM, prompt_text, run

L = 100_000


def state(message, previous=None, prefs=None, history=()):
    return {"messages": [*history, HumanMessage(message)], "previous_request": previous,
            "preferences": prefs or {}}


def parse_with(reply, st, monkeypatch):
    llm = FakeLLM(reply)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    out = run(nodes.parse_request(st))
    return out, llm


# =========================================================================== unit (fake LLM)
def test_returns_the_structured_reply(monkeypatch):
    reply = BuyerRequest(intent="recommend", budget_max_pkr=35 * L, city="Lahore",
                         transmission="automatic")
    out, llm = parse_with(reply, state("35 lakh tak automatic gari chahiye Lahore mein"), monkeypatch)
    assert out == {"request": reply}
    assert [schema for schema, _ in llm.calls] == [BuyerRequest]   # one structured-output call


def test_prompt_has_message_previous_request_and_preferences(monkeypatch):
    previous = BuyerRequest(intent="recommend", budget_max_pkr=35 * L, city="Lahore")
    st = state("only automatics", previous=previous, prefs={"body_types": ["Hatchback"]})
    _, llm = parse_with(previous.model_copy(update={"transmission": "automatic"}), st, monkeypatch)
    text = prompt_text(llm.calls[0][1])
    assert "only automatics" in text
    assert "3500000" in text and "Lahore" in text       # previous_request, as JSON
    assert "Hatchback" in text                          # saved preferences


def test_parses_the_latest_message_not_the_whole_chat(monkeypatch):
    history = [HumanMessage("family car under 35 lakh in Karachi"), AIMessage("Here are three...")]
    previous = BuyerRequest(intent="recommend", budget_max_pkr=35 * L, city="Karachi")
    st = state("what about Lahore?", previous=previous, history=history)
    _, llm = parse_with(previous.model_copy(update={"city": "Lahore"}), st, monkeypatch)
    text = prompt_text(llm.calls[0][1])
    assert "what about Lahore?" in text
    assert "family car under 35 lakh in Karachi" not in text   # older turns live in previous_request
    assert "Here are three" not in text


def test_unparseable_reply_falls_back_to_a_question(monkeypatch):
    out, _ = parse_with(None, state("asdf qwerty"), monkeypatch)
    req = out["request"]
    assert isinstance(req, BuyerRequest)
    assert req.intent == "question" and req.question_text == "asdf qwerty"


def test_invented_budget_is_dropped(monkeypatch):
    reply = BuyerRequest(intent="recommend", budget_max_pkr=25 * L, city="Lahore")
    out, _ = parse_with(reply, state("suggest a family car for Lahore"), monkeypatch)
    assert out["request"].budget_max_pkr is None
    assert out["request"].city == "Lahore"   # the guard touches only the budget


def test_invented_budget_falls_back_to_the_previous_one(monkeypatch):
    previous = BuyerRequest(intent="recommend", budget_max_pkr=35 * L, city="Lahore")
    reply = previous.model_copy(update={"budget_max_pkr": 28 * L})   # "cheaper" made up as 28
    out, _ = parse_with(reply, state("what about cheaper ones?", previous=previous), monkeypatch)
    assert out["request"].budget_max_pkr == 35 * L


def test_invented_budget_falls_back_to_the_saved_one(monkeypatch):
    reply = BuyerRequest(intent="recommend", budget_max_pkr=25 * L)
    out, _ = parse_with(reply, state("suggest a car with good resale",
                                     prefs={"budget_max_pkr": 30 * L}), monkeypatch)
    assert out["request"].budget_max_pkr == 30 * L


@pytest.mark.parametrize("message", ["35 lac tak", "budget 3.5 million", "1.2 crore",
                                     "پینتیس لاکھ تک", "paintees lakh tak"])
def test_stated_budget_is_kept(message, monkeypatch):
    reply = BuyerRequest(intent="recommend", budget_max_pkr=35 * L)
    out, _ = parse_with(reply, state(message), monkeypatch)
    assert out["request"].budget_max_pkr == 35 * L


def test_saved_budget_is_not_invented(monkeypatch):
    reply = BuyerRequest(intent="recommend", budget_max_pkr=30 * L)
    out, _ = parse_with(reply, state("suggest a car with good resale",
                                     prefs={"budget_max_pkr": 30 * L}), monkeypatch)
    assert out["request"].budget_max_pkr == 30 * L


def test_invented_minimum_budget_is_dropped(monkeypatch):
    previous = BuyerRequest(intent="recommend", budget_max_pkr=35 * L)
    reply = previous.model_copy(update={"budget_min_pkr": 20 * L, "transmission": "automatic"})
    out, _ = parse_with(reply, state("only automatics", previous=previous), monkeypatch)
    assert out["request"].budget_min_pkr is None
    assert out["request"].budget_max_pkr == 35 * L and out["request"].transmission == "automatic"


# =========================================================================== integration (Gemini)
def lower(x):
    return x.lower() if isinstance(x, str) else x


def models_of(req):
    return {(m.make.lower(), m.model.lower()) for m in req.makes_models}


PREV = BuyerRequest(intent="recommend", budget_max_pkr=35 * L, city="Lahore")
PREV_AUTO = PREV.model_copy(update={"transmission": "automatic"})
PREV_NO_BUDGET = BuyerRequest(intent="recommend", city="Lahore", body_type="Sedan")

# (id, message, previous_request, saved preferences, expected)
# expected: field -> value (strings compared ignoring case), a set of allowed values, or a
# callable(request) -> bool for anything else.
CASES = [
    ("roman-urdu", "35 lakh tak automatic gari chahiye Lahore mein", None, None,
     {"budget_max_pkr": 35 * L, "transmission": "automatic", "city": "lahore",
      "intent": {"recommend", "find_listings"}}),
    ("lac", "Family car under 35 lac for Lahore", None, None,
     {"budget_max_pkr": 35 * L, "city": "lahore", "intent": "recommend"}),
    ("million", "My budget is 3.5 million and I want a sedan", None, None,
     {"budget_max_pkr": 35 * L, "body_type": "sedan"}),
    ("crore", "1.2 crore tak SUV chahiye", None, None,
     {"budget_max_pkr": 120 * L, "body_type": "suv"}),
    ("L-suffix", "35L hatchback in Karachi", None, None,
     {"budget_max_pkr": 35 * L, "body_type": "hatchback", "city": "karachi"}),
    ("range", "Something between 20 and 30 lakh in Isb", None, None,
     {"budget_min_pkr": 20 * L, "budget_max_pkr": 30 * L, "city": "islamabad"}),
    ("urdu-script", "مجھے لاہور میں 40 لاکھ تک کی گاڑی چاہیے", None, None,
     {"budget_max_pkr": 40 * L, "city": "lahore"}),
    ("se-kam", "50 lakh se kam mein koi achi sedan batao, fuel average acha ho", None, None,
     {"budget_max_pkr": 50 * L, "body_type": "sedan",
      "priorities": lambda r: "fuel_economy" in r.priorities}),
    ("compare", "Corolla vs Civic, which holds its resale value better?", None, None,
     {"intent": "compare", "budget_max_pkr": None,
      "makes_models": lambda r: {("toyota", "corolla"), ("honda", "civic")} <= models_of(r),
      "priorities": lambda r: "resale" in r.priorities}),
    ("question", "Is the Suzuki Alto good on fuel?", None, None,
     {"intent": "question", "budget_max_pkr": None,
      "makes_models": lambda r: ("suzuki", "alto") in models_of(r)}),
    ("listings", "Show me Corolla listings in Pindi under 45 lakh", None, None,
     {"intent": "find_listings", "city": "rawalpindi", "budget_max_pkr": 45 * L,
      "makes_models": lambda r: ("toyota", "corolla") in models_of(r)}),
    ("no-budget", "I need a reliable family car", None, None,
     {"budget_max_pkr": None, "budget_min_pkr": None, "city": None, "intent": "recommend"}),
    ("follow-up-transmission", "only automatics", PREV, None,
     {"transmission": "automatic", "budget_max_pkr": 35 * L, "city": "lahore", "intent": "recommend"}),
    ("follow-up-city", "what about Karachi?", PREV_AUTO, None,
     {"city": "karachi", "budget_max_pkr": 35 * L, "transmission": "automatic", "intent": "recommend"}),
    ("follow-up-cheaper", "what about cheaper ones?", PREV, None,
     {"budget_max_pkr": lambda r: r.budget_max_pkr is not None and r.budget_max_pkr <= 35 * L,
      "city": "lahore", "intent": "recommend"}),
    ("budget-answer", "45 lakh", PREV_NO_BUDGET, None,
     {"budget_max_pkr": 45 * L, "city": "lahore", "body_type": "sedan", "intent": "recommend"}),
    ("saved-preferences", "suggest a car with good resale", None,
     {"budget_max_pkr": 30 * L, "cities": ["Lahore"]},
     {"budget_max_pkr": {None, 30 * L}, "city": {None, "lahore"},
      "priorities": lambda r: "resale" in r.priorities}),
]


@pytest.mark.integration
@pytest.mark.parametrize("message,previous,prefs,expected",
                         [c[1:] for c in CASES], ids=[c[0] for c in CASES])
def test_parse_request_with_gemini(message, previous, prefs, expected):
    req = run(nodes.parse_request(state(message, previous=previous, prefs=prefs)))["request"]
    for field, want in expected.items():
        got = getattr(req, field)
        if callable(want):
            assert want(req), f"{field}: {got!r}"
        elif isinstance(want, set):
            assert lower(got) in want, f"{field}: {got!r} not in {want}"
        else:
            assert lower(got) == want, f"{field}: {got!r} != {want!r}"
