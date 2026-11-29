"""The reporter agent: final user-facing markdown answer (single LLM call)."""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from multi_agent_ecommerce.agents.analyst import make_llm
from multi_agent_ecommerce.agents.prompts import REPORTER_PROMPT
from multi_agent_ecommerce.agents.windowing import window_messages

REPORTER_TOOL_CHARS = 4_000  # reporter must reuse exact numbers from tool output


def write_report(conversation: list, handoff: str, turn_artifacts: list[str], config=None):
    """Compose the final answer from the coordinator handoff + evidence."""
    system = REPORTER_PROMPT
    if handoff:
        system += f"\n\n## Coordinator handoff\n{handoff}"
    if turn_artifacts:
        paths = "\n".join(f"- {p}" for p in turn_artifacts)
        system += f"\n\n## Charts produced this turn\n{paths}"
    return make_llm().invoke(
        [SystemMessage(content=system)]
        + window_messages(conversation, max_tool_chars=REPORTER_TOOL_CHARS),
        config=config,
    )
