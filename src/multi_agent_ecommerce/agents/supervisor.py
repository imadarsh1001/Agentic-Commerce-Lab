"""Supervisor routing decision (structured output) for the team graph."""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from multi_agent_ecommerce.agents.llm import PRIMARY, make_llm
from multi_agent_ecommerce.agents.prompts import SUPERVISOR_PROMPT

logger = logging.getLogger(__name__)


class Route(BaseModel):
    """One delegation step decided by the supervisor."""

    destination: Literal["analyst", "viz", "reporter"]
    instruction: str = Field(
        description=(
            "Precise, self-contained task for the specialist: what to compute "
            "or chart, including filters (delivered only, year, category) and "
            "which result_id to reuse."
        )
    )


def make_supervisor_llm(backend: str = PRIMARY):
    """Route parser for a backend; returns (Route, reasoning text)."""
    # A forced tool call is portable across Numes and Workers AI; Pydantic
    # validates the args, so a malformed route still fails loudly.
    forced = make_llm(backend).bind_tools([Route], tool_choice="Route")

    def invoke(messages, config=None):
        message = forced.invoke(messages, config=config)
        if not message.tool_calls:
            raise ValueError("supervisor did not call the Route tool")
        reasoning = message.additional_kwargs.get("reasoning", "")
        return Route.model_validate(message.tool_calls[0]["args"]), reasoning

    return RunnableLambda(invoke)


SUPERVISOR_SYSTEM = SUPERVISOR_PROMPT

# A turn that ends on the analyst's AIMessage is treated as an unfinished
# assistant message, so the model continues that answer instead of routing.
# Always close with an explicit decision request from the user side.
ROUTE_REQUEST = (
    "Decide the next step for this user turn. Call the Route tool now with the "
    "destination and instruction. Route to analyst or viz if more evidence is "
    "needed, or to reporter once the results above are sufficient. Never answer "
    "the data question yourself. Do not respond with JSON text."
)


def decide_route(
    conversation: list, config=None, backend: str = PRIMARY
) -> tuple[Route, str]:
    """Route the current turn: returns the structured decision and its reasoning."""
    llm = make_supervisor_llm(backend)
    decision, reasoning = llm.invoke(
        [SystemMessage(content=SUPERVISOR_SYSTEM)]
        + list(conversation)
        + [HumanMessage(content=ROUTE_REQUEST)],
        config=config,
    )
    logger.info(
        "supervisor -> %s | %s", decision.destination, decision.instruction[:100]
    )
    return decision, reasoning
