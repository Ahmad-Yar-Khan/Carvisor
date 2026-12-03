"""Price a car from the terminal.

    python -m agents.pricing.cli "2018 Corolla GLi 85000 km Lahore manual"
    python -m agents.pricing.cli "Civic 2017 Karachi"          # asks for the mileage
    python -m agents.pricing.cli --user-id 2 "..."             # save to demo user 2
    python -m agents.pricing.cli --no-save "..."               # don't save the report

If the graph pauses for missing information, you are asked in the terminal and the graph
resumes with your answer. With LANGSMITH_TRACING=true in .env, each run appears in LangSmith.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from langgraph.types import Command

from agents.pricing.graph import build_graph
from agents.pricing.mcp_client import MCPToolError
from db.config import load_env


async def run(text: str, user_id: int | None) -> int:
    graph = build_graph()
    # thread_id names this conversation in the checkpointer: resuming uses the same one.
    # run_name and tags only label the trace in LangSmith.
    config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": user_id},
              "run_name": "pricing_agent", "tags": ["pricing", "cli"]}

    result = await graph.ainvoke({"user_input": text}, config)
    while "__interrupt__" in result:
        question = result["__interrupt__"][0].value["question"]
        answer = ""
        while not answer:
            try:
                answer = input(f"{question}\n> ").strip()
            except EOFError:
                print("\nNo answer given; stopping.", file=sys.stderr)
                return 1
        result = await graph.ainvoke(Command(resume=answer), config)

    print()
    print(result["report"])
    if result.get("report_id"):
        print(f"\n(Saved as report #{result['report_id']} for user {user_id}.)")
    elif user_id is not None:
        print("\n(The report could not be saved; see the warning above.)")
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):   # Urdu text and ± on a Windows console
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Mandi AI pricing agent")
    parser.add_argument("text", help="the car, in your own words (English, Urdu or mixed)")
    parser.add_argument("--user-id", type=int, default=1, help="demo user to save the report for")
    parser.add_argument("--no-save", action="store_true", help="don't save the report")
    args = parser.parse_args()
    load_env()   # .env -> os.environ, before any LangChain call (LangSmith reads it there)
    try:
        return asyncio.run(run(args.text, None if args.no_save else args.user_id))
    except NotImplementedError as e:
        print(f"Not written yet: {e}", file=sys.stderr)
        return 2
    except MCPToolError as e:
        print(f"Market data error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
