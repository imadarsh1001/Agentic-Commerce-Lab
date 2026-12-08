"""Team graph: supervisor → analyst / viz → reporter, with checkpointing."""

from __future__ import annotations

import logging
import sqlite3
import threading
from typing import Annotated, Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents.analyst import make_analyst
from multi_agent_ecommerce.agents.llm import run_with_fallback
from multi_agent_ecommerce.agents.reporter import write_report
from multi_agent_ecommerce.agents.supervisor import decide_route
from multi_agent_ecommerce.agents.viz import make_viz
from multi_agent_ecommerce.agents.windowing import window_messages

logger = logging.getLogger(__name__)

TURN_RESET = "__reset__"


def _extend_or_reset(current: list[Any] | None, update: Any) -> list[Any]:
    if update == TURN_RESET:
        return []
    return list(current or []) + list(update or [])


class TeamState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    next: str
    handoff: str
    artifacts: Annotated[list[str], lambda cur, upd: list(cur or []) + list(upd or [])]
    turn_artifacts: Annotated[list[str], _extend_or_reset]
    trace: Annotated[list[dict], _extend_or_reset]


def begin_turn(state: TeamState) -> dict:
    """Reset per-turn bookkeeping (one graph.invoke == one user turn)."""
    return {
        "iterations": 0,
        "next": "",
        "handoff": "",
        "turn_artifacts": TURN_RESET,
        "trace": TURN_RESET,
    }


def _on_event(config):
    return (config or {}).get("configurable", {}).get("on_event")


def _message_trace(messages: list[AnyMessage]) -> list[dict]:
    """Reasoning, tool calls and result previews from a node's new messages."""
    items = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            reasoning = (msg.additional_kwargs or {}).get("reasoning")
            if reasoning:
                items.append({"kind": "reasoning", "text": str(reasoning)})
            for call in msg.tool_calls or []:
                items.append(
                    {
                        "kind": "tool_call",
                        "name": call.get("name", ""),
                        "args": call.get("args") or {},
                    }
                )
        elif isinstance(msg, ToolMessage):
            items.append(
                {
                    "kind": "tool_result",
                    "name": msg.name or "",
                    "text": str(msg.content)[:600],
                }
            )
    return items


def supervisor_node(state: TeamState, config=None) -> dict:
    result, events = run_with_fallback(
        lambda backend: decide_route(
            window_messages(state["messages"]), config=config, backend=backend
        ),
        on_event=_on_event(config),
    )
    decision, reasoning = result
    trace = list(events)
    if reasoning:
        trace.append({"kind": "reasoning", "text": str(reasoning)})
    trace.append(
        {
            "kind": "route",
            "text": f"{decision.destination}: {decision.instruction}",
        }
    )
    return {
        "next": decision.destination,
        "handoff": decision.instruction,
        "trace": trace,
    }


def route_after_supervisor(state: TeamState) -> str:
    """Deterministic hop budget: once exhausted, force the reporter to close out."""
    if state.get("iterations", 0) >= config.MAX_HOPS:
        logger.info("hop budget (%d) exhausted -> reporter", config.MAX_HOPS)
        return "reporter"
    return state["next"]


CHART_SAVED_PREFIX = "chart saved: "


def _chart_paths(new_messages: list[AnyMessage]) -> list[str]:
    paths = []
    for msg in new_messages:
        if isinstance(msg, ToolMessage) and str(msg.content).startswith(CHART_SAVED_PREFIX):
            paths.append(str(msg.content).splitlines()[0][len(CHART_SAVED_PREFIX):].strip())
    return paths


def _run_specialist(agent, state: TeamState, config=None) -> dict:
    handoff = state.get("handoff") or "Continue the analysis."
    conversation = window_messages(state["messages"]) + [HumanMessage(content=handoff)]
    result = agent.invoke({"messages": conversation}, config=config)
    new_messages = result["messages"][len(conversation):]
    return {
        "messages": new_messages,
        "iterations": state.get("iterations", 0) + 1,
        "turn_artifacts": _chart_paths(new_messages),
    }


def analyst_node(state: TeamState, config=None) -> dict:
    logger.info("-> analyst")
    result, events = run_with_fallback(
        lambda backend: _run_specialist(make_analyst(backend), state, config=config),
        on_event=_on_event(config),
    )
    return {**result, "trace": events + _message_trace(result["messages"])}


def viz_node(state: TeamState, config=None) -> dict:
    logger.info("-> viz")
    result, events = run_with_fallback(
        lambda backend: _run_specialist(make_viz(backend), state, config=config),
        on_event=_on_event(config),
    )
    return {**result, "trace": events + _message_trace(result["messages"])}


def reporter_node(state: TeamState, config=None) -> dict:
    logger.info("-> reporter")
    answer, events = run_with_fallback(
        lambda backend: write_report(
            state["messages"],
            handoff=state.get("handoff") or "",
            turn_artifacts=state.get("turn_artifacts") or [],
            config=config,
            backend=backend,
        ),
        on_event=_on_event(config),
    )
    return {
        "messages": [answer],
        "turn_artifacts": [],
        "trace": events + _message_trace([answer]),
    }


def build_graph(checkpointer=None):
    graph = StateGraph(TeamState)
    graph.add_node("begin_turn", begin_turn)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("analyst", analyst_node)
    graph.add_node("viz", viz_node)
    graph.add_node("reporter", reporter_node)

    graph.add_edge(START, "begin_turn")
    graph.add_edge("begin_turn", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {"analyst": "analyst", "viz": "viz", "reporter": "reporter"},
    )
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("viz", "supervisor")
    graph.add_edge("reporter", END)
    return graph.compile(checkpointer=checkpointer)


_graph = None
_graph_lock = threading.Lock()


def get_graph():
    """Process-wide compiled team graph with a SQLite checkpointer."""
    global _graph
    with _graph_lock:
        if _graph is None:
            config.CHECKPOINTS_DB.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(config.CHECKPOINTS_DB), check_same_thread=False)
            _graph = build_graph(checkpointer=SqliteSaver(conn))
        return _graph
