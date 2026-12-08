"""Streamlit UI logic tests (no LLM, no server)."""

from langchain_core.messages import AIMessage, HumanMessage

from multi_agent_ecommerce.ui.app import _sql_used


def _sql_message(query: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "run_sql", "args": {"query": query}, "id": "call_1"}],
    )


def test_sql_used_only_includes_the_current_turn():
    messages = [
        HumanMessage(content="first question"),
        _sql_message("SELECT 1"),
        AIMessage(content="first answer"),
        HumanMessage(content="second question"),
        _sql_message("SELECT 2"),
        AIMessage(content="second answer"),
    ]
    assert _sql_used(messages) == ["SELECT 2"]
