"""llm-conversation-history: ordered conversation message list for LLM turns.

A :class:`ConversationHistory` stores :class:`Message` objects in order,
provides role-based filtering, trims to a max length while preserving system
messages, and converts to the ``list[dict]`` format expected by
Anthropic / OpenAI APIs.

Quick start::

    from llm_conversation_history import ConversationHistory

    history = ConversationHistory()
    history.add_system("You are a helpful assistant.")
    history.add_user("What is 2 + 2?")
    history.add_assistant("The answer is 4.")
    history.add_user("And 3 + 3?")

    # Feed directly to an API
    messages = history.to_api_messages()

    # Trim to last 10 turns (system messages always kept)
    history.trim(max_messages=10)
"""

from .core import ConversationHistory, Message

__all__ = ["ConversationHistory", "Message"]
__version__ = "0.1.0"
