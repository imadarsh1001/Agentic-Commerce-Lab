"""Terminal REPL driving the full supervisor team.

Usage: uv run python -m multi_agent_ecommerce.ui.cli
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from multi_agent_ecommerce.agents.llm import FALLBACK, PRIMARY, backend_ready
from multi_agent_ecommerce.data import warehouse
from multi_agent_ecommerce.graph import get_graph
from multi_agent_ecommerce.logging_setup import setup_logging


def _print_trace(messages) -> None:
    """Compact trace of node hops, tool calls and truncated tool output."""
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                args = call["args"]
                if "query" in args:
                    print(f"  -> run_sql: {args['query'].splitlines()[0][:100]}")
                else:
                    print(f"  -> create_chart: {args}")
        elif isinstance(msg, ToolMessage):
            first_line = str(msg.content).splitlines()[0][:110]
            print(f"  <- {first_line}")


def main() -> int:
    setup_logging()
    if not (backend_ready(PRIMARY) or backend_ready(FALLBACK)):
        print(
            "No LLM credentials found.\n"
            "Copy .env.example to .env and set CF_GATEWAY_ID + CF_AIG_TOKEN (or "
            "LLM_API_KEY / NUMES_API_KEY), and/or CF_ACCOUNT_ID + CF_API_TOKEN "
            "for the Workers AI fallback."
        )
        return 1

    warehouse.ensure_db()
    graph = get_graph()

    print("Olist analytics team — type a question ('exit' to quit)")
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

        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"configurable": {"thread_id": "cli"}},
        )
        _print_trace(result["messages"])
        for path in result.get("turn_artifacts") or []:
            print(f"  [chart] {path}")
        final = result["messages"][-1].content
        print(f"\nassistant> {final}")


if __name__ == "__main__":
    raise SystemExit(main())
