"""Minimal terminal REPL for headless runs.

Usage: uv run python -m multi_agent_ecommerce.ui.cli
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents.analyst import make_analyst
from multi_agent_ecommerce.data import warehouse
from multi_agent_ecommerce.logging_setup import setup_logging


def _print_trace(messages) -> None:
    """Compact trace of every tool call + truncated tool output."""
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                query = call["args"].get("query", "")
                first_line = query.splitlines()[0][:100] if query else ""
                print(f"  -> run_sql: {first_line}")
        elif isinstance(msg, ToolMessage):
            content = msg.content or ""
            first_line = str(content).splitlines()[0][:100]
            print(f"  <- {first_line}")


def main() -> int:
    setup_logging()
    if not config.GROQ_API_KEY:
        print(
            "No GROQ_API_KEY found.\n"
            "Copy .env.example to .env and paste your key from "
            "https://console.groq.com/keys"
        )
        return 1

    warehouse.ensure_db()
    agent = make_analyst()

    print("Olist analyst CLI — type a question ('exit' to quit)")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            return 0

        result = agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"configurable": {"thread_id": "cli"}},
        )
        _print_trace(result["messages"])
        final = result["messages"][-1].content
        print(f"\nassistant> {final}")


if __name__ == "__main__":
    raise SystemExit(main())
