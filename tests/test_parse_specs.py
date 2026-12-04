"""parse_specs (agents/pricing/nodes.py): the user's words -> CarSpecs.

The fake-LLM tests check the wiring (structured output, prompt, what is returned), not the
model's understanding.

The three @pytest.mark.integration tests call real Gemini (3 requests of quota) and check
the understanding: English, Roman Urdu, and Urdu script with fields missing. Skipped
unless you ask for them:

    python -m pytest tests/test_parse_specs.py -q                  # fakes, no quota
    python -m pytest tests/test_parse_specs.py -q -m integration   # real Gemini
"""

import os

import pytest

from agents.pricing import nodes
from agents.pricing.schemas import CarSpecs
from db.config import load_env
from pricing_helpers import COROLLA, FakeLLM, run


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM(specs=COROLLA)
    monkeypatch.setattr(nodes, "get_llm", lambda: llm)
    return llm


def sent_text(messages) -> str:
    """The text of every message sent, joined. Not str(messages): that repr-escapes
    newlines, so a multi-line prompt would never match."""
    return "\n".join(m[1] if isinstance(m, tuple) else m.content for m in messages)


# --------------------------------------------------------------------------- fake LLM
def test_returns_specs_from_structured_output(fake_llm):
    out = run(nodes.parse_specs({"user_input": "2018 Corolla GLi 85000 km Lahore manual"}))
    assert fake_llm.schema is CarSpecs, "use get_llm().with_structured_output(CarSpecs)"
    assert out == {"specs": COROLLA}, "return only the key you changed: {'specs': ...}"


def test_sends_system_prompt_and_user_text(fake_llm):
    text = "2018 ki Corolla GLi, 85 hazar chali hai, Lahore"
    run(nodes.parse_specs({"user_input": text}))
    assert len(fake_llm.calls) == 1, "one LLM call per parse"
    sent = sent_text(fake_llm.calls[0])
    assert text in sent
    assert nodes.PARSE_SYSTEM_PROMPT.strip() in sent, "send PARSE_SYSTEM_PROMPT as the system message"
    assert "TODO" not in nodes.PARSE_SYSTEM_PROMPT, "write PARSE_SYSTEM_PROMPT"


def test_follow_up_answers_are_parsed_too(fake_llm):
    """check_missing appends answers on new lines; all of it must reach the LLM."""
    run(nodes.parse_specs({"user_input": "2018 Corolla Lahore\n85000 km"}))
    assert "2018 Corolla Lahore\n85000 km" in sent_text(fake_llm.calls[0])


def test_model_returning_none_does_not_crash(fake_llm):
    """with_structured_output can return None when the reply doesn't fit the schema."""
    fake_llm.specs = None
    out = run(nodes.parse_specs({"user_input": "hello"}))
    assert out["specs"] is None or isinstance(out["specs"], CarSpecs)


# --------------------------------------------------------------------------- real Gemini
def need_key():
    load_env()
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key or key.startswith("your-"):
        pytest.skip("GEMINI_API_KEY not set")


@pytest.mark.integration
def test_real_english():
    need_key()
    s = run(nodes.parse_specs({"user_input": "2018 Corolla GLi 85000 km Lahore manual"}))["specs"]
    assert (s.make, s.model, s.year, s.mileage_km) == ("Toyota", "Corolla", 2018, 85000)
    assert s.city == "Lahore" and s.transmission == "manual"
    assert s.variant and "gli" in s.variant.lower()


@pytest.mark.integration
def test_real_roman_urdu():
    need_key()
    s = run(nodes.parse_specs({"user_input":
        "2017 ki Honda Civic Oriel hai, 1 lakh 20 hazar chali hui, Karachi mein, automatic"}))["specs"]
    assert (s.make, s.model, s.year, s.mileage_km) == ("Honda", "Civic", 2017, 120000)
    assert s.city == "Karachi" and s.transmission == "automatic"


@pytest.mark.integration
def test_real_urdu_script_never_guesses_year_or_mileage():
    need_key()
    s = run(nodes.parse_specs({"user_input": "سوزوکی آلٹو VXR بیچنی ہے، اسلام آباد"}))["specs"]
    assert (s.make, s.model) == ("Suzuki", "Alto")
    assert s.year is None and s.mileage_km is None, "year and mileage weren't given: leave them None"
    assert s.city == "Islamabad"
