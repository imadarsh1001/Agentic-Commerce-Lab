"""Team graph: supervisor → analyst / viz → reporter, with checkpointing."""

from __future__ import annotations

import logging
import sqlite3
import threading
from typing import Annotated, Any

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents.analyst import make_analyst
from multi_agent_ecommerce.agents.reporter import write_report
from multi_agent_ecommerce.agents.supervisor import decide_route
from multi_agent_ecommerce.agents.viz import make_viz
from multi_agent_ecommerce.agents.windowing import window_messages

logger = logging.getLogger(__name__)

TURN_RESET = "__reset__"


def _extend_or_reset(current: list[str] | None, update: Any) -> list[str]:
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


def begin_turn(state: TeamState) -> dict:
    """Reset per-turn bookkeeping (one graph.invoke == one user turn)."""
    return {"iterations": 0, "next": "", "handoff": "", "turn_artifacts": TURN_RESET}


def supervisor_node(state: TeamState, config=None) -> dict:
    decision = decide_route(window_messages(state["messages"]), config=config)
    return {"next": decision.destination, "handoff": decision.instruction}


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
    return _run_specialist(make_analyst(), state, config=config)


def viz_node(state: TeamState, config=None) -> dict:
    logger.info("-> viz")
    return _run_specialist(make_viz(), state, config=config)


def reporter_node(state: TeamState, config=None) -> dict:
    logger.info("-> reporter")
    answer = write_report(
        state["messages"],
        handoff=state.get("handoff") or "",
        turn_artifacts=state.get("turn_artifacts") or [],
        config=config,
    )
    return {"messages": [answer], "turn_artifacts": []}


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
