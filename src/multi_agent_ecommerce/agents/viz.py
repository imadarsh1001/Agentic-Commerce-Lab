"""The viz agent: SQL prep + structured chart generation."""

from __future__ import annotations

from langgraph.prebuilt import create_react_agent

from multi_agent_ecommerce.agents.llm import PRIMARY, make_llm
from multi_agent_ecommerce.agents.prompts import VIZ_PROMPT
from multi_agent_ecommerce.tools.charts import create_chart
from multi_agent_ecommerce.tools.sql_exec import run_sql


def make_viz(backend: str = PRIMARY):
    return create_react_agent(
        make_llm(backend),
        tools=[run_sql, create_chart],
        prompt=VIZ_PROMPT,
        name="viz",
    )
