"""Render the per-answer thinking / routing / tool trace."""

from __future__ import annotations

import streamlit as st


def render_trace(items: list[dict]) -> None:
    for item in items:
        kind = item.get("kind")
        if kind == "reasoning":
            st.caption("Reasoning")
            st.markdown(item.get("text", ""))
        elif kind == "tool_call":
            name = item.get("name") or "tool"
            args = item.get("args") or {}
            if name == "run_sql" and args.get("query"):
                st.caption("run_sql")
                st.code(args["query"], language="sql")
            else:
                st.caption(name)
                st.json(args, expanded=False)
        elif kind == "tool_result":
            st.caption(f"{item.get('name') or 'tool'} result")
            st.code(item.get("text", ""))
        else:
            st.caption(item.get("text", ""))
