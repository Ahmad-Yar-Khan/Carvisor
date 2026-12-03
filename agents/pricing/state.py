"""The pricing graph's state: the one object every node reads from and writes to.

A node never edits the state in place. It returns a dict with only the keys it changed,
e.g. {"specs": CarSpecs(...)}, and LangGraph merges that into the state. With a plain
TypedDict (no reducers), "merge" means "overwrite that key".

total=False: keys start absent and appear as nodes fill them in. The graph is invoked with
just {"user_input": "..."}; read the rest with state.get("key").
"""

from __future__ import annotations

from typing import Any, TypedDict

from agents.pricing.schemas import CarSpecs, PriceRange


class PricingState(TypedDict, total=False):
    user_input: str                   # everything the user said, answers to follow-up questions appended
    specs: CarSpecs | None            # parse_specs: structured specs extracted by the LLM
    missing_fields: list[str]         # check_missing: required fields still empty when it last ran
    comparables: list[dict[str, Any]] # fetch_comparables: rows from the market server's get_comparables
    relaxations: list[str]            # fetch_comparables: how the search was widened (its widening_steps)
    price_range: PriceRange | None    # compute_range: the numbers, from pure Python
    report: str                       # write_report: the text shown to the user
    report_id: int | None             # save_report: saved_reports.id, or None if not saved
