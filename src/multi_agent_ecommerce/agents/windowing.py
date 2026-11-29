"""Message-window trimming to keep long conversations inside LLM context."""

from __future__ import annotations

from langchain_core.messages import AnyMessage, ToolMessage

DEFAULT_MAX_MESSAGES = 40
DEFAULT_MAX_TOOL_CHARS = 1_500


def window_messages(
    messages: list[AnyMessage],
    max_messages: int = DEFAULT_MAX_MESSAGES,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
) -> list[AnyMessage]:
    """Trim a conversation to the tail ``max_messages`` messages.

    Tool outputs (markdown tables) dominate token usage: older ToolMessages
    are truncated to ``max_tool_chars`` chars; the most recent few are kept
    verbatim so current numbers stay exact. System messages are dropped —
    callers prepend their own prompt.
    """
    kept = list(messages)[-max_messages:]
    window: list[AnyMessage] = []
    truncate_from = max(0, len(kept) - 4)  # keep the last 4 tool outputs verbatim
    for i, msg in enumerate(kept):
        if isinstance(msg, ToolMessage) and i < truncate_from:
            content = str(msg.content)
            if len(content) > max_tool_chars:
                msg = ToolMessage(
                    content=content[:max_tool_chars]
                    + f"\n...[truncated {len(content) - max_tool_chars} chars]",
                    name=getattr(msg, "name", None) or "tool",
                    tool_call_id=msg.tool_call_id,
                )
        window.append(msg)
    return window
