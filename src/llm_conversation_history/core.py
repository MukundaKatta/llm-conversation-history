"""Ordered conversation message list for LLM turns.

Stores :class:`Message` objects in order with helpers for the most common
operations: append by role, filter by role, find the last message of a
given role, trim to a sliding window, and emit the ``list[dict]`` format
expected by Anthropic and OpenAI.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

_VALID_ROLES = frozenset({"user", "assistant", "system"})


@dataclass
class Message:
    """A single conversation message.

    Attributes:
        role: Speaker role — ``"user"``, ``"assistant"``, or ``"system"``.
        content: Text content of the message.
    """

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Serialise to ``{"role": ..., "content": ...}``."""
        return {"role": self.role, "content": self.content}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Restore from a plain dict."""
        return cls(role=data["role"], content=data["content"])

    def __repr__(self) -> str:
        preview = self.content[:40]
        suffix = "…" if len(self.content) > 40 else ""
        return f"Message(role={self.role!r}, content={preview + suffix!r})"


class ConversationHistory:
    """Ordered list of :class:`Message` objects for a single conversation.

    Provides helpers for appending messages by role, filtering by role,
    trimming to a sliding window (while retaining system messages), and
    converting to the ``list[dict]`` format expected by LLM APIs.

    Args:
        messages: Optional initial list of :class:`Message` objects.

    Example::

        history = ConversationHistory()
        history.add_system("You are helpful.")
        history.add_user("Hello!")
        history.add_assistant("Hi there!")
        api_payload = history.to_api_messages()
    """

    def __init__(self, messages: list[Message] | None = None) -> None:
        self._messages: list[Message] = list(messages) if messages else []

    # ------------------------------------------------------------------
    # Append helpers
    # ------------------------------------------------------------------

    def add(self, role: str, content: str) -> Message:
        """Append a message with an arbitrary role.

        Args:
            role: Message role (``"user"``, ``"assistant"``, or
                ``"system"``; any string is accepted for extensibility).
            content: Text content.

        Returns:
            The appended :class:`Message`.

        Raises:
            TypeError: If *role* or *content* is not a string.
        """
        if not isinstance(role, str):
            raise TypeError(f"role must be a str, got {type(role).__name__!r}.")
        if not isinstance(content, str):
            raise TypeError(f"content must be a str, got {type(content).__name__!r}.")
        msg = Message(role=role, content=content)
        self._messages.append(msg)
        return msg

    def add_user(self, content: str) -> Message:
        """Append a ``"user"`` message."""
        return self.add("user", content)

    def add_assistant(self, content: str) -> Message:
        """Append an ``"assistant"`` message."""
        return self.add("assistant", content)

    def add_system(self, content: str) -> Message:
        """Append a ``"system"`` message."""
        return self.add("system", content)

    # ------------------------------------------------------------------
    # Collection interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        return iter(list(self._messages))

    def __getitem__(self, index: int | slice) -> Message | list[Message]:
        return self._messages[index]

    def __repr__(self) -> str:
        return f"ConversationHistory(messages={len(self._messages)})"

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------

    def by_role(self, role: str) -> list[Message]:
        """Return all messages with *role* in order.

        Args:
            role: Role to filter on.

        Returns:
            List of matching :class:`Message` objects (may be empty).
        """
        return [m for m in self._messages if m.role == role]

    def user_messages(self) -> list[Message]:
        """Return all ``"user"`` messages."""
        return self.by_role("user")

    def assistant_messages(self) -> list[Message]:
        """Return all ``"assistant"`` messages."""
        return self.by_role("assistant")

    def system_messages(self) -> list[Message]:
        """Return all ``"system"`` messages."""
        return self.by_role("system")

    def last(self) -> Message | None:
        """Return the most recent message, or ``None`` if empty."""
        return self._messages[-1] if self._messages else None

    def last_by_role(self, role: str) -> Message | None:
        """Return the most recent message with *role*, or ``None``.

        Args:
            role: Role to search for.

        Returns:
            Last matching :class:`Message` or ``None``.
        """
        for msg in reversed(self._messages):
            if msg.role == role:
                return msg
        return None

    def last_user(self) -> Message | None:
        """Return the most recent ``"user"`` message, or ``None``."""
        return self.last_by_role("user")

    def last_assistant(self) -> Message | None:
        """Return the most recent ``"assistant"`` message, or ``None``."""
        return self.last_by_role("assistant")

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Remove all messages."""
        self._messages.clear()

    def trim(self, max_messages: int) -> None:
        """Trim the history to at most *max_messages* entries.

        System messages are always retained regardless of *max_messages*.
        Non-system messages are trimmed from the *oldest* end.

        Args:
            max_messages: Maximum number of messages to keep.  When the
                current length is already within budget, this is a no-op.

        Raises:
            ValueError: If *max_messages* is less than 1.
        """
        if max_messages < 1:
            raise ValueError(f"max_messages must be >= 1, got {max_messages!r}.")
        if len(self._messages) <= max_messages:
            return

        # Indices of the non-system messages, in original order.
        non_system_indices = [i for i, m in enumerate(self._messages) if m.role != "system"]

        # How many non-system slots remain after reserving space for system msgs?
        n_system = len(self._messages) - len(non_system_indices)
        budget = max(0, max_messages - n_system)

        # Keep the most recent (tail) non-system messages; drop the oldest.
        # Track by position rather than object identity so that duplicate
        # Message instances (the same object stored more than once) are
        # handled correctly.
        kept_indices = set(non_system_indices[-budget:]) if budget > 0 else set()

        self._messages = [
            m for i, m in enumerate(self._messages) if m.role == "system" or i in kept_indices
        ]

    # ------------------------------------------------------------------
    # API conversion
    # ------------------------------------------------------------------

    def to_api_messages(self) -> list[dict[str, str]]:
        """Convert to the ``list[dict]`` format expected by LLM APIs.

        Returns:
            List of ``{"role": str, "content": str}`` dicts.
        """
        return [m.to_dict() for m in self._messages]

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise the history to a plain ``dict``.

        Returns:
            ``{"messages": [{"role": ..., "content": ...}, ...]}``
        """
        return {"messages": [m.to_dict() for m in self._messages]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConversationHistory:
        """Restore from a plain ``dict`` (inverse of :meth:`to_dict`).

        Args:
            data: Mapping produced by :meth:`to_dict`.

        Returns:
            :class:`ConversationHistory` with the same messages.
        """
        messages = [Message.from_dict(d) for d in data.get("messages", [])]
        return cls(messages)
