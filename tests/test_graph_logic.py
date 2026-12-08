"""Graph logic tests: windowing, routing budget, chart-path extraction."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents import reporter, supervisor
from multi_agent_ecommerce.agents.supervisor import Route
from multi_agent_ecommerce.agents.windowing import window_messages
from multi_agent_ecommerce.graph import (
    CHART_SAVED_PREFIX,
    _chart_paths,
    _message_trace,
    begin_turn,
    build_graph,
    route_after_supervisor,
)


def _tool_msg(text: str, idx: int) -> ToolMessage:
    return ToolMessage(content=text, name="run_sql", tool_call_id=f"call_{idx}")


def test_window_drops_old_messages():
    msgs = [HumanMessage(content=f"q{i}") for i in range(60)]
    window = window_messages(msgs, max_messages=10)
    assert len(window) == 10
    assert window[-1].content == "q59"


def test_window_truncates_old_tool_output_but_keeps_recent():
    big = "x" * 5_000
    msgs = (
        [HumanMessage(content="q")]
        + [_tool_msg(big, i) for i in range(10)]
        + [AIMessage(content="done")]
    )
    window = window_messages(msgs, max_tool_chars=100)
    older_tools = [m for m in window[:-4] if isinstance(m, ToolMessage)]
    recent_tools = [m for m in window[-4:] if isinstance(m, ToolMessage)]
    assert all(len(str(m.content)) <= 200 for m in older_tools)  # truncated
    assert all(len(str(m.content)) == 5_000 for m in recent_tools)  # verbatim


def test_budget_edge_forces_reporter():
    state = {"iterations": config.MAX_HOPS, "next": "analyst"}
    assert route_after_supervisor(state) == "reporter"


def test_budget_edge_respects_route_below_budget():
    state = {"iterations": 0, "next": "viz"}
    assert route_after_supervisor(state) == "viz"


def test_begin_turn_resets_per_turn_fields():
    state = {"iterations": 3, "turn_artifacts": ["chart.png"], "handoff": "x", "next": "viz"}
    patch = begin_turn(state)
    assert patch["iterations"] == 0
    assert patch["turn_artifacts"] == "__reset__"
    assert patch["handoff"] == ""
    assert patch["trace"] == "__reset__"


def test_message_trace_extracts_reasoning_calls_and_results():
    msgs = [
        AIMessage(
            content="",
            additional_kwargs={"reasoning": "think"},
            tool_calls=[
                {"name": "run_sql", "args": {"query": "SELECT 1"}, "id": "c1"}
            ],
        ),
        ToolMessage(content="rows", name="run_sql", tool_call_id="c1"),
        AIMessage(content="done"),
    ]
    items = _message_trace(msgs)
    assert [item["kind"] for item in items] == [
        "reasoning",
        "tool_call",
        "tool_result",
    ]
    assert items[1]["args"] == {"query": "SELECT 1"}
    assert items[2]["name"] == "run_sql"


def test_chart_paths_extracted_from_tool_messages():
    msgs = [
        ToolMessage(
            content=CHART_SAVED_PREFIX + "C:/out/chart_bar_ab12.png\n(details)",
            name="create_chart",
            tool_call_id="c1",
        ),
        ToolMessage(content="plain result", name="run_sql", tool_call_id="c2"),
    ]
    assert _chart_paths(msgs) == ["C:/out/chart_bar_ab12.png"]


def test_graph_compiles_without_llm_calls():
    graph = build_graph()
    nodes = set(graph.get_graph().nodes)
    assert {"begin_turn", "supervisor", "analyst", "viz", "reporter"} <= nodes


def test_supervisor_input_closes_with_decision_request(monkeypatch):
    captured = {}

    class FakeLLM:
        def invoke(self, messages, config=None):
            captured["messages"] = messages
            return Route(destination="analyst", instruction="compute revenue"), "why"

    monkeypatch.setattr(supervisor, "make_supervisor_llm", lambda *_: FakeLLM())

    decision, reasoning = supervisor.decide_route([HumanMessage(content="q")])

    assert decision.destination == "analyst"
    assert reasoning == "why"
    assert isinstance(captured["messages"][0], SystemMessage)
    assert isinstance(captured["messages"][-1], HumanMessage)
    assert captured["messages"][-1].content == supervisor.ROUTE_REQUEST


def test_reporter_input_closes_with_final_answer_request(monkeypatch):
    captured = {}

    class FakeLLM:
        def invoke(self, messages, config=None):
            captured["messages"] = messages
            return AIMessage(content="report")

    monkeypatch.setattr(reporter, "make_llm", lambda *_: FakeLLM())

    result = reporter.write_report(
        [HumanMessage(content="q")], handoff="present the result", turn_artifacts=[]
    )

    assert result.content == "report"
    assert isinstance(captured["messages"][0], SystemMessage)
    assert "present the result" in captured["messages"][0].content
    assert isinstance(captured["messages"][-1], HumanMessage)
    assert captured["messages"][-1].content == reporter.FINAL_ANSWER_REQUEST
