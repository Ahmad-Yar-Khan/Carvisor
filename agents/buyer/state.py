"""The buyer graph's state.

Unlike the pricing graph, a buyer thread is a multi-turn chat: the same thread_id is used
for every message, and the checkpointer keeps this state between turns. So there are two
kinds of key:

- Kept across turns: messages, preferences, request (it becomes previous_request on the
  next turn, so "only automatics" can update the last search).
- Per turn: everything else. start_turn clears them when a new user message arrives, so a
  follow-up never sees the last turn's evidence, draft or retry count.

`messages` has a reducer (add_messages): a node returns {"messages": [new_message]} and it
is APPENDED, not overwritten. Every other key is overwritten by the value a node returns.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from agents.buyer.schemas import BuyerAnswer, BuyerRequest, Evidence, Verification


class BuyerState(TypedDict, total=False):
    # ---- kept across turns
    messages: Annotated[list[AnyMessage], add_messages]   # the chat: HumanMessage / AIMessage
    preferences: dict[str, Any]          # load_preferences: saved preferences (users server)
    request: BuyerRequest | None         # parse_request: this turn's request
    previous_request: BuyerRequest | None  # start_turn: last turn's request (or the partial one
                                           # check_missing is completing)
    # ---- per turn
    missing_fields: list[str]            # check_missing: what it asked for (non-empty = re-parse)
    asks: int                            # check_missing: questions asked this turn
    candidates: list[dict[str, Any]]     # branch nodes: models to look at, with stats/listings
    evidence: Evidence | None            # gather_evidence
    draft_answer: BuyerAnswer | None     # compose_answer
    verification: Verification | None   # verify_grounding
    retries: int                         # compose_answer: re-drafts after failed verification
    final_answer: str                    # finish: the rendered Markdown shown to the user


# Keys start_turn resets at the beginning of every turn.
PER_TURN_DEFAULTS: dict[str, Any] = {
    "missing_fields": [], "asks": 0, "candidates": [], "evidence": None, "draft_answer": None,
    "verification": None, "retries": 0, "final_answer": "",
}
