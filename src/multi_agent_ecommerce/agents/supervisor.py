"""Supervisor routing decision (structured output) for the team graph."""

from __future__ import annotations

import logging
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from multi_agent_ecommerce.agents.analyst import make_llm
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


def make_supervisor_llm():
    # Native JSON-schema structured output (strict): schema compliance is
    # enforced provider-side, so the route can't come back malformed.
    return make_llm().with_structured_output(Route, method="json_schema", strict=True)


SUPERVISOR_SYSTEM = SUPERVISOR_PROMPT

# A turn that ends on the analyst's AIMessage is treated as an unfinished
# assistant message, so the model continues that answer instead of routing.
# Always close with an explicit decision request from the user side.
ROUTE_REQUEST = (
    "Decide the next step for this user turn. Route to analyst or viz if more "
    "evidence is needed, or to reporter once the results above are sufficient. "
    "Never answer the data question yourself. Respond only with the Route JSON."
)


def decide_route(conversation: list, config=None) -> Route:
    """Route the current turn: returns the structured decision."""
    llm = make_supervisor_llm()
    decision = llm.invoke(
        [SystemMessage(content=SUPERVISOR_SYSTEM)]
        + list(conversation)
        + [HumanMessage(content=ROUTE_REQUEST)],
        config=config,
    )
    logger.info("supervisor -> %s | %s", decision.destination, decision.instruction[:100])
    return decision
