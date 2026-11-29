"""The analyst agent: ReAct loop around the sandboxed run_sql tool."""

from __future__ import annotations

import logging

from langchain.chat_models import init_chat_model
from langgraph.prebuilt import create_react_agent

from multi_agent_ecommerce import config
from multi_agent_ecommerce.agents.prompts import ANALYST_PROMPT
from multi_agent_ecommerce.tools.sql_exec import run_sql

logger = logging.getLogger(__name__)


def make_llm(max_retries: int = 4):
    """Groq chat model (retrying 429s), from GROQ_MODEL env config."""
    return init_chat_model(
        config.GROQ_MODEL,
        model_provider="groq",
        api_key=config.GROQ_API_KEY or None,
        max_retries=max_retries,
    )


def make_analyst():
    return create_react_agent(
        make_llm(),
        tools=[run_sql],
        prompt=ANALYST_PROMPT,
        name="analyst",
    )
