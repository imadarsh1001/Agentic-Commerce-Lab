"""The reporter agent: final user-facing markdown answer (single LLM call)."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from multi_agent_ecommerce.agents.llm import PRIMARY, make_llm
from multi_agent_ecommerce.agents.prompts import REPORTER_PROMPT
from multi_agent_ecommerce.agents.windowing import window_messages

REPORTER_TOOL_CHARS = 4_000  # reporter must reuse exact numbers from tool output

# A turn that ends on the specialist's AIMessage reads as an unfinished
# assistant message, so the model continues it instead of writing a report.
# Always close with an explicit final-answer request from the user side.
FINAL_ANSWER_REQUEST = (
    "Write the final standalone answer for the user now. Do not continue or "
    "append to the specialist's last message; restate the complete answer with "
    "the key numbers."
)


def write_report(
    conversation: list,
    handoff: str,
    turn_artifacts: list[str],
    config=None,
    backend: str = PRIMARY,
):
    """Compose the final answer from the coordinator handoff + evidence."""
    system = REPORTER_PROMPT
    if handoff:
        system += f"\n\n## Coordinator handoff\n{handoff}"
    if turn_artifacts:
        paths = "\n".join(f"- {p}" for p in turn_artifacts)
        system += f"\n\n## Charts produced this turn\n{paths}"
    return make_llm(backend).invoke(
        [SystemMessage(content=system)]
        + window_messages(conversation, max_tool_chars=REPORTER_TOOL_CHARS)
        + [HumanMessage(content=FINAL_ANSWER_REQUEST)],
        config=config,
    )
