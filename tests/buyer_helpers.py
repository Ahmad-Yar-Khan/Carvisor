"""Fakes and fixed data shared by the buyer agent tests (not a test file itself)."""

import asyncio
import copy
import re

from langchain_core.messages import AIMessage

from agents.buyer.schemas import BuyerAnswer, BuyerRequest, MakeModel

L = 100_000   # one lakh


def run(coro):
    return asyncio.run(coro)


def prompt_text(messages) -> str:
    """Everything sent to the LLM in one call, as one string (tuples or message objects)."""
    parts = []
    for m in messages:
        parts.append(str(m[1]) if isinstance(m, tuple) else str(getattr(m, "content", m)))
    return "\n".join(parts)


class FakeLLM:
    """Stands in for Gemini. with_structured_output(schema) returns a runnable whose
    ainvoke pops the next reply queued for that schema (the last one repeats). Without
    structured output, ainvoke returns an AIMessage. Records (schema, messages) per call."""

    def __init__(self, *replies, by_schema=None):
        self.by_schema = {k: list(v) for k, v in (by_schema or {}).items()}
        if replies:
            self.by_schema.setdefault("default", list(replies))
        self.calls = []

    def _next(self, schema):
        queue = self.by_schema.get(schema) or self.by_schema.get("default") or [None]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def with_structured_output(self, schema, **_):
        llm = self

        class Bound:
            schema_ = schema

            async def ainvoke(self, messages, *_, **__):
                llm.calls.append((schema, messages))
                return copy.deepcopy(llm._next(schema))
        return Bound()

    async def ainvoke(self, messages, *_, **__):
        self.calls.append((None, messages))
        return AIMessage(content="text")

    def calls_for(self, schema):
        return [m for s, m in self.calls if s is schema]


# --------------------------------------------------------------------------- a small market
AFFORDABLE = [  # what get_affordable_models returns, most listings first
    {"make": "Toyota", "model": "Corolla", "newest_affordable_year": 2018, "median_pkr": 41 * L,
     "median_lakh": 41.0, "listing_count": 7, "has_knowledge_note": True},
    {"make": "Changan", "model": "Alsvin", "newest_affordable_year": 2022, "median_pkr": 40 * L,
     "median_lakh": 40.0, "listing_count": 6, "has_knowledge_note": False},
]
LISTINGS = [
    {"id": "LS-1", "title": "2018 Toyota Corolla GLi", "make": "Toyota", "model": "Corolla",
     "variant": "GLi", "year": 2018, "mileage_km": 85_000, "city": "Lahore", "transmission": "manual",
     "fuel": "petrol", "body_type": "Sedan", "price_pkr": 39 * L, "price_lakh": 39.0},
    {"id": "LS-2", "title": "2022 Changan Alsvin Comfort", "make": "Changan", "model": "Alsvin",
     "variant": "Comfort", "year": 2022, "mileage_km": 30_000, "city": "Lahore",
     "transmission": "automatic", "fuel": "petrol", "body_type": "Sedan", "price_pkr": 41 * L,
     "price_lakh": 41.0},
    {"id": "LS-3", "title": "2016 Honda Civic Oriel", "make": "Honda", "model": "Civic",
     "variant": "Oriel", "year": 2016, "mileage_km": 90_000, "city": "Karachi",
     "transmission": "automatic", "fuel": "petrol", "body_type": "Sedan", "price_pkr": 44 * L,
     "price_lakh": 44.0},
]
COVERED = {"Toyota": ["Corolla"], "Honda": ["Civic"], "Suzuki": ["Alto"]}
SOURCE = {"id": "S3", "title": "Why the big three keep their value", "publisher": "Profit",
          "date": "2023-05-01"}


def chunk(make, model, section, text, n=1):
    slug = f"{make}-{model}".lower()
    return {"id": f"car/{slug}#{section.split()[0].lower()}-{n}", "make": make, "model": model,
            "section": section, "content": text, "sources": [SOURCE]}


class FakeMCP:
    """All three MCP servers in one object. Tests change the attributes to steer it and
    read .calls to see what the agent asked for. Install with monkeypatch on
    agents.common.mcp_client.call_tool."""

    def __init__(self):
        self.prefs: dict = {}
        self.affordable = copy.deepcopy(AFFORDABLE)
        self.listings = copy.deepcopy(LISTINGS)
        self.calls: list[tuple[str, str, dict]] = []
        self.fail: set[str] = set()   # tool names that raise MCPToolError

    def called(self, tool):
        return [args for _, t, args in self.calls if t == tool]

    async def call_tool(self, server, tool, args):
        from agents.common.mcp_client import MCPToolError
        args = {k: v for k, v in args.items() if v is not None}
        self.calls.append((server, tool, args))
        if tool in self.fail:
            raise MCPToolError(f"{tool} failed")
        return getattr(self, tool)(**args)

    # users
    def get_preferences(self, user_id):
        return {"user_id": user_id, "preferences": dict(self.prefs)}

    def save_preferences(self, user_id, preferences):
        self.prefs.update(preferences)
        return {"user_id": user_id, "preferences": dict(self.prefs)}

    # market
    def get_affordable_models(self, budget_max_pkr, limit=10, **filters):
        return {"data_as_of": "2025 market snapshot",
                "models": [m for m in self.affordable if m["median_pkr"] <= budget_max_pkr][:limit]}

    def search_listings(self, make=None, model=None, price_max=None, limit=10, **_):
        rows = [r for r in self.listings
                if (make is None or r["make"].lower() == make.lower())
                and (model is None or r["model"].lower() == model.lower())
                and (price_max is None or r["price_pkr"] <= price_max)]
        rows.sort(key=lambda r: r["price_pkr"])
        return {"data_as_of": "2025 market snapshot", "total_matches": len(rows), "listings": rows[:limit]}

    def get_price_stats(self, make, model, year_min=None, city=None, **_):
        from agents.common.mcp_client import MCPToolError
        if model.lower() not in ("corolla", "civic"):
            raise MCPToolError(f"No 2025 market data for {make} {model} with these filters.")
        med = 41 * L if model.lower() == "corolla" else 44 * L
        return {"count": 120, "median_pkr": med, "p25_pkr": med - 3 * L, "p75_pkr": med + 3 * L,
                "median_lakh": med / L, "p25_lakh": med / L - 3, "p75_lakh": med / L + 3,
                "typical_mileage_km": 80_000,
                "filters": {"make": make, "model": model, "year_min": year_min, "city": city}}

    # knowledge
    def list_covered_models(self):
        return {"models": [{"make": m, "models": ms} for m, ms in COVERED.items()], "sections": []}

    def get_note_section(self, make, model, section):
        return {"make": make, "model": model, "section": section,
                "chunks": [{k: v for k, v in chunk(make, model, section,
                                                   f"{section} of the {model}: parts are easy to find. [S3]").items()
                            if k in ("id", "content", "sources")}]}

    def search_car_knowledge(self, query, make=None, model=None, limit=5):
        if make is None:   # a search across all notes
            return {"search_mode": "text-only",
                    "results": [chunk("Toyota", "Corolla", "Ownership", f"About {query}: resale is strong.")]}
        if model.lower() == "alto" and "fuel" in query:
            return {"search_mode": "text-only", "results": [chunk(
                make, model, "Variants and specs", "Fuel economy: No reliable source found.")]}
        return {"search_mode": "text-only",
                "results": [chunk(make, model, "Ownership", f"{model} {query}: easy to find.")][:limit]}


# --------------------------------------------------------------------------- a regex "LLM" parser
KNOWN = {"corolla": ("Toyota", "Corolla"), "civic": ("Honda", "Civic"), "alto": ("Suzuki", "Alto")}


def fake_parse(text: str, previous: BuyerRequest | None) -> BuyerRequest:
    """Understands just enough of the messages the graph tests send. Short messages are
    follow-ups: they change what they mention and keep the rest of previous."""
    low = text.lower()
    update: dict = {}
    if m := re.search(r"(\d+)\s*lakh", low):
        update["budget_max_pkr"] = int(m.group(1)) * L
    for city in ("Lahore", "Karachi"):
        if city.lower() in low:
            update["city"] = city
    if "automatic" in low:
        update["transmission"] = "automatic"
    models = [MakeModel(make=mk, model=md) for k, (mk, md) in KNOWN.items() if k in low]
    if models:
        update["makes_models"] = models
    if "fuel" in low:
        update["priorities"] = ["fuel_economy"]
    if previous is not None and len(text.split()) <= 3:
        return previous.model_copy(update=update)
    intent = ("compare" if " vs " in low else "find_listings" if "listings" in low
              else "question" if low.rstrip().endswith("?") else "recommend")
    return BuyerRequest(intent=intent, question_text=text if intent == "question" else None, **update)


INTENT_NODES = {"recommend": "shortlist_models", "find_listings": "find_listings",
                "compare": "compare_models", "question": "gather_evidence"}


def fake_route_by_intent(state):
    req = state.get("request")
    return INTENT_NODES.get(getattr(req, "intent", None), "gather_evidence")


CLEAN_ANSWER = BuyerAnswer(answer_markdown="Here is what I found in the data.")
