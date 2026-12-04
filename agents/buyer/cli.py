"""Chat with the buyer agent in the terminal.

    python -m agents.buyer.cli                 # demo user 1; preferences are loaded and saved
    python -m agents.buyer.cli --user-id 2
    python -m agents.buyer.cli --no-memory     # don't load or save preferences

Every message in one session goes to the same thread_id, so follow-ups work:
"family car under 35 lakh in Lahore", then "only automatics", then "what about Karachi?".
Type /new to start a fresh thread (saved preferences still apply), /quit to leave.
If the agent asks a question (a missing budget), your next line is the answer.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agents.buyer.graph import build_graph
from db.config import load_env


def read_line(prompt: str) -> str | None:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return None


async def chat(user_id: int | None) -> int:
    graph = build_graph()

    def new_config():
        return {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": user_id},
                "run_name": "buyer_agent", "tags": ["buyer", "cli"]}

    config = new_config()
    print("Mandi AI buyer assistant. Prices and listings come from a 2025 PakWheels market "
          "snapshot, not live ads.\nType /new for a new conversation, /quit to leave.\n")
    while True:
        text = read_line("you> ")
        if text is None or text in ("/quit", "/exit"):
            print()
            return 0
        if not text:
            continue
        if text == "/new":
            config = new_config()
            print("(new conversation)\n")
            continue

        result = await graph.ainvoke({"messages": [HumanMessage(text)]}, config)
        while "__interrupt__" in result:
            answer = read_line(f"mandi> {result['__interrupt__'][0].value['question']}\nyou> ")
            if answer is None:
                print("\nNo answer given; stopping.", file=sys.stderr)
                return 1
            result = await graph.ainvoke(Command(resume=answer), config)
        print(f"\nmandi> {result.get('final_answer') or '(no answer)'}\n")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):   # Urdu text on a Windows console
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Mandi AI buyer agent (interactive)")
    parser.add_argument("--user-id", type=int, default=1, help="demo user whose preferences to use")
    parser.add_argument("--no-memory", action="store_true", help="don't load or save preferences")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every node's decisions")
    args = parser.parse_args()
    load_env()
    logging.basicConfig(level=logging.WARNING, format="  [%(name)s] %(message)s")
    # Preference saves are always shown (CLAUDE.md: log every save); -v shows the rest.
    logging.getLogger("mandi.buyer").setLevel(logging.INFO if args.verbose else logging.WARNING)
    logging.getLogger("mandi.buyer.memory").setLevel(logging.INFO)
    try:
        return asyncio.run(chat(None if args.no_memory else args.user_id))
    except NotImplementedError as e:
        print(f"Not written yet: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
