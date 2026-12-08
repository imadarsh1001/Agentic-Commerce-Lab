"""The analyst agent: ReAct loop around the sandboxed run_sql tool."""

from __future__ import annotations

import logging

from langgraph.prebuilt import create_react_agent

from multi_agent_ecommerce.agents.llm import PRIMARY, make_llm
from multi_agent_ecommerce.agents.prompts import ANALYST_PROMPT
from multi_agent_ecommerce.tools.sql_exec import run_sql

logger = logging.getLogger(__name__)


def make_analyst(backend: str = PRIMARY):
    return create_react_agent(
        make_llm(backend),
        tools=[run_sql],
        prompt=ANALYST_PROMPT,
        name="analyst",
    )
