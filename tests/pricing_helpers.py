"""Fixed data and fakes shared by the pricing agent tests (not a test file itself)."""

import asyncio

from langchain_core.messages import AIMessage

from agents.pricing.schemas import CarSpecs


def run(coro):
    return asyncio.run(coro)


def comp(i, price, year=2018, mileage=60000, city="Lahore", variant="GLi 1.3 VVTi"):
    """One comparable, shaped like a row from the market server's get_comparables."""
    return {"id": f"C{i}", "variant": variant, "year": year, "mileage_km": mileage,
            "city": city, "registered_in": city, "transmission": "manual",
            "price_pkr": price, "price_lakh": price / 100_000}


def comps(prices, **kw):
    return [comp(i, p, **kw) for i, p in enumerate(prices)]


# Ten prices in steps of 4 lakh: 30, 34, ..., 66 lakh.
# Inclusive quartiles (= Postgres percentile_cont = numpy default): 39, 48 and 57 lakh.
TEN = comps([3_000_000 + 400_000 * i for i in range(10)])

COROLLA = CarSpecs(make="Toyota", model="Corolla", variant="GLi", year=2018,
                   mileage_km=85000, city="Lahore", transmission="manual")


class FakeLLM:
    """Stands in for Gemini, so tests need no API key or quota. Records every call.

    with_structured_output(schema) returns itself, and ainvoke then returns `specs`
    (the object a real model would have extracted). Without it, ainvoke returns an
    AIMessage with `text`, like a plain chat call.
    """

    def __init__(self, specs=None, text="Priced in line with similar 2018 GLis in Lahore."):
        self.specs, self.text = specs, text
        self.calls, self.schema = [], None

    def with_structured_output(self, schema, **_):
        self.schema = schema
        return self

    async def ainvoke(self, messages, *_, **__):
        self.calls.append(messages)
        return self.specs if self.schema else AIMessage(content=self.text)
