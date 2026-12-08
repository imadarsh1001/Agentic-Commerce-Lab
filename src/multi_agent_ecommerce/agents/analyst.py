"""The analyst agent: ReAct loop around the sandboxed run_sql tool."""

from __future__ import annotations

import logging

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents.prompts import ANALYST_PROMPT
from multi_agent_ecommerce.tools.sql_exec import run_sql

logger = logging.getLogger(__name__)


def make_llm(max_retries: int = 4):
    """Numes chat model (OpenAI-compatible), from LLM_MODEL env config."""
    return ChatOpenAI(
        model=config.LLM_MODEL,
        base_url=config.LLM_BASE_URL,
        api_key=config.NUMES_API_KEY or None,
        max_retries=max_retries,
        timeout=config.LLM_TIMEOUT_S,
        temperature=0,
        # Numes routes to any matching endpoint; require the ones that really
        # support the tools / structured output each call sends.
        extra_body={"provider": {"require_parameters": True}},
    )


def make_analyst():
    return create_react_agent(
        make_llm(),
        tools=[run_sql],
        prompt=ANALYST_PROMPT,
        name="analyst",
    )
