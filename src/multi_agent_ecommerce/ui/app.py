"""Streamlit chat UI for the Olist analytics agent team.

Run: uv run streamlit run src/multi_agent_ecommerce/ui/app.py
"""

from __future__ import annotations

import logging
import uuid

import streamlit as st

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents.llm import (
    FALLBACK,
    PRIMARY,
    backend_ready,
    primary_label,
)
from multi_agent_ecommerce.data import warehouse
from multi_agent_ecommerce.graph import get_graph
from multi_agent_ecommerce.logging_setup import setup_logging
from multi_agent_ecommerce.ui.trace import render_trace

logger = logging.getLogger(__name__)

SAMPLE_QUESTIONS = [
    "What was the total delivered revenue per year, and which year grew fastest?",
    "Which 5 product categories generate the most delivered revenue?",
    "What share of payments is made by credit card vs boleto?",
    "How many unique customers does Olist have, and how many ordered more than once?",
    "Show the average delivery delay for delivered orders per state, as a bar chart.",
    "What is the average review score by month? Chart it as a line.",
]


def _new_thread() -> None:
    st.session_state["thread_id"] = f"st-{uuid.uuid4().hex[:8]}"
    st.session_state["history"] = []


def _init() -> None:
    if "thread_id" not in st.session_state:
        _new_thread()


def _has_backend() -> bool:
    return backend_ready(PRIMARY) or backend_ready(FALLBACK)


def _render_history() -> None:
    for entry in st.session_state["history"]:
        with st.chat_message(entry["role"]):
            if entry["role"] == "assistant" and entry.get("trace"):
                with st.expander(f"Thinking & tool calls ({len(entry['trace'])})"):
                    render_trace(entry["trace"])
            st.markdown(entry["content"])
            for chart in entry.get("charts", []):
                try:
                    st.image(chart)
                except OSError:
                    st.caption(f"[chart file missing: {chart}]")


def _handle_question(question: str) -> None:
    st.session_state["history"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        status = st.status("Routing to the analytics team…", state="running")
        answer = None
        trace: list[dict] = []
        charts: list[str] = []
        thread_config = {
            "configurable": {
                "thread_id": st.session_state["thread_id"],
                "on_event": lambda event: status.write(event["text"]),
            }
        }
        try:
            graph = get_graph()
            hop = {"supervisor": "Supervising…"}
            for chunk in graph.stream(
                {"messages": [("user", question)]},
                thread_config,
                stream_mode="updates",
            ):
                # stream_mode="updates" yields {node_name: update} dicts
                for node in chunk:
                    label = hop.get(node, {"analyst": "Analyst: running SQL queries…",
                                           "viz": "Viz agent: rendering chart…",
                                           "reporter": "Writing the report…",
                                           "begin_turn": None}.get(node))
                    if label:
                        status.update(label=label)

            state = graph.get_state(thread_config).values
            final_msg = state["messages"][-1]
            answer = getattr(final_msg, "content", None) or "(no answer)"
            trace = state.get("trace") or []
            charts = [p for p in (state.get("turn_artifacts") or [])]
            status.update(label="Done", state="complete", expanded=False)
        except Exception as e:  # noqa: BLE001 — surface a friendly bubble
            status.update(label="Something went wrong", state="error")
            logger.exception("graph invocation failed")
            try:
                state = graph.get_state(thread_config).values
                trace = state.get("trace") or []
            except Exception:  # noqa: BLE001 — trace is best-effort
                pass
            answer = (
                f"**The team hit an error.** Try rephrasing the question.\n\n"
                f"`{type(e).__name__}: {str(e)[:300]}`"
            )

        if trace:
            with st.expander(f"Thinking & tool calls ({len(trace)})"):
                render_trace(trace)
        st.markdown(answer)
        for chart in charts:
            try:
                st.image(chart)
            except OSError:
                st.caption(f"[chart file missing: {chart}]")

    st.session_state["history"].append(
        {"role": "assistant", "content": answer, "charts": charts, "trace": trace}
    )


def main() -> None:
    setup_logging()
    st.set_page_config(page_title="Olist Analytics Team", page_icon="🛒", layout="centered")
    _init()

    st.title("🛒 Olist Analytics Team")
    st.caption("Multi-agent text-to-SQL over the Olist e-commerce dataset (DuckDB, read-only)")

    if not _has_backend():
        st.error(
            "**Missing LLM credentials.** Copy `.env.example` to `.env` and set "
            "`LLM_API_KEY` (or `NUMES_API_KEY`) for Numes, and/or "
            "`CF_ACCOUNT_ID` + `CF_API_TOKEN` for the Workers AI fallback.",
            icon="🔑",
        )
        st.stop()

    with st.sidebar:
        st.subheader("Session")
        st.caption(f"Primary: `{primary_label()}`")
        st.caption(f"Fallback: `{config.WORKERS_AI_MODEL}` (Workers AI)")
        st.caption(f"Thread: `{st.session_state['thread_id']}`")
        if st.button("New conversation", use_container_width=True):
            _new_thread()
            st.rerun()

        st.subheader("Sample questions")
        for i, q in enumerate(SAMPLE_QUESTIONS):
            if st.button(q, key=f"sample_{i}", use_container_width=True):
                st.session_state["pending_question"] = q
                st.rerun()

    _render_history()

    if question := st.session_state.pop("pending_question", None):
        warehouse.ensure_db()  # lazy-build on first use
        _handle_question(question)
    elif question := st.chat_input("Ask about the Olist dataset…"):
        warehouse.ensure_db()  # lazy-build on first use
        _handle_question(question)


if __name__ == "__main__":
    main()
