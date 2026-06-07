"""Tests for llm-conversation-history."""

from __future__ import annotations

import pytest

from llm_conversation_history import ConversationHistory, Message

# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------


def test_message_attributes():
    m = Message(role="user", content="Hello")
    assert m.role == "user"
    assert m.content == "Hello"


def test_message_to_dict():
    m = Message(role="assistant", content="Hi")
    assert m.to_dict() == {"role": "assistant", "content": "Hi"}


def test_message_from_dict():
    m = Message.from_dict({"role": "user", "content": "Hello"})
    assert m.role == "user"
    assert m.content == "Hello"


def test_message_roundtrip():
    m = Message(role="system", content="Be helpful.")
    m2 = Message.from_dict(m.to_dict())
    assert m2.role == m.role
    assert m2.content == m.content


def test_message_repr():
    m = Message(role="user", content="Hello")
    r = repr(m)
    assert "user" in r
    assert "Hello" in r


def test_message_repr_truncates_long_content():
    m = Message(role="user", content="x" * 100)
    r = repr(m)
    assert "…" in r


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_empty_init():
    h = ConversationHistory()
    assert len(h) == 0


def test_init_with_messages():
    msgs = [Message("user", "Hi"), Message("assistant", "Hello")]
    h = ConversationHistory(msgs)
    assert len(h) == 2


def test_init_copy():
    msgs = [Message("user", "Hi")]
    h = ConversationHistory(msgs)
    msgs.clear()
    assert len(h) == 1  # not affected by clearing original list


# ---------------------------------------------------------------------------
# add helpers
# ---------------------------------------------------------------------------


def test_add_user():
    h = ConversationHistory()
    m = h.add_user("Hello")
    assert m.role == "user"
    assert m.content == "Hello"
    assert len(h) == 1


def test_add_assistant():
    h = ConversationHistory()
    m = h.add_assistant("Hi there")
    assert m.role == "assistant"


def test_add_system():
    h = ConversationHistory()
    m = h.add_system("You are helpful.")
    assert m.role == "system"


def test_add_generic():
    h = ConversationHistory()
    m = h.add("custom_role", "content")
    assert m.role == "custom_role"


def test_add_non_string_role_raises():
    h = ConversationHistory()
    with pytest.raises(TypeError, match="role must be a str"):
        h.add(123, "content")  # type: ignore[arg-type]


def test_add_non_string_content_raises():
    h = ConversationHistory()
    with pytest.raises(TypeError, match="content must be a str"):
        h.add("user", 99)  # type: ignore[arg-type]


def test_add_returns_message():
    h = ConversationHistory()
    m = h.add_user("test")
    assert isinstance(m, Message)


# ---------------------------------------------------------------------------
# Collection interface
# ---------------------------------------------------------------------------


def test_len():
    h = ConversationHistory()
    assert len(h) == 0
    h.add_user("a")
    assert len(h) == 1
    h.add_assistant("b")
    assert len(h) == 2


def test_iter_order():
    h = ConversationHistory()
    h.add_user("first")
    h.add_assistant("second")
    h.add_user("third")
    contents = [m.content for m in h]
    assert contents == ["first", "second", "third"]


def test_getitem_positive():
    h = ConversationHistory()
    h.add_user("a")
    h.add_assistant("b")
    assert h[0].content == "a"
    assert h[1].content == "b"


def test_getitem_negative():
    h = ConversationHistory()
    h.add_user("first")
    h.add_assistant("last")
    assert h[-1].content == "last"


def test_getitem_slice():
    h = ConversationHistory()
    h.add_user("a")
    h.add_assistant("b")
    h.add_user("c")
    sliced = h[1:]
    assert len(sliced) == 2
    assert sliced[0].content == "b"


# ---------------------------------------------------------------------------
# Filtering by role
# ---------------------------------------------------------------------------


def test_by_role():
    h = ConversationHistory()
    h.add_user("u1")
    h.add_assistant("a1")
    h.add_user("u2")
    users = h.by_role("user")
    assert len(users) == 2
    assert all(m.role == "user" for m in users)


def test_user_messages():
    h = ConversationHistory()
    h.add_system("sys")
    h.add_user("u1")
    h.add_assistant("a1")
    h.add_user("u2")
    assert len(h.user_messages()) == 2


def test_assistant_messages():
    h = ConversationHistory()
    h.add_user("u")
    h.add_assistant("a1")
    h.add_assistant("a2")
    assert len(h.assistant_messages()) == 2


def test_system_messages():
    h = ConversationHistory()
    h.add_system("sys1")
    h.add_user("u")
    h.add_system("sys2")
    assert len(h.system_messages()) == 2


def test_by_role_empty():
    h = ConversationHistory()
    assert h.by_role("user") == []


# ---------------------------------------------------------------------------
# last / last_by_role
# ---------------------------------------------------------------------------


def test_last_empty():
    h = ConversationHistory()
    assert h.last() is None


def test_last():
    h = ConversationHistory()
    h.add_user("a")
    h.add_assistant("b")
    assert h.last().content == "b"


def test_last_user():
    h = ConversationHistory()
    h.add_user("first user")
    h.add_assistant("reply")
    h.add_user("second user")
    assert h.last_user().content == "second user"


def test_last_user_none():
    h = ConversationHistory()
    h.add_assistant("a")
    assert h.last_user() is None


def test_last_assistant():
    h = ConversationHistory()
    h.add_user("u")
    h.add_assistant("reply")
    assert h.last_assistant().content == "reply"


def test_last_assistant_none():
    h = ConversationHistory()
    h.add_user("u")
    assert h.last_assistant() is None


def test_last_by_role_custom():
    h = ConversationHistory()
    h.add("tool", "result1")
    h.add("tool", "result2")
    assert h.last_by_role("tool").content == "result2"


# ---------------------------------------------------------------------------
# clear
# ---------------------------------------------------------------------------


def test_clear():
    h = ConversationHistory()
    h.add_user("a")
    h.add_assistant("b")
    h.clear()
    assert len(h) == 0


def test_clear_then_add():
    h = ConversationHistory()
    h.add_user("a")
    h.clear()
    h.add_user("b")
    assert len(h) == 1
    assert h[0].content == "b"


# ---------------------------------------------------------------------------
# trim
# ---------------------------------------------------------------------------


def test_trim_no_op_when_within_budget():
    h = ConversationHistory()
    h.add_user("a")
    h.add_assistant("b")
    h.trim(max_messages=10)
    assert len(h) == 2


def test_trim_drops_oldest_non_system():
    h = ConversationHistory()
    h.add_user("old1")
    h.add_assistant("old2")
    h.add_user("recent1")
    h.add_assistant("recent2")
    h.trim(max_messages=2)
    assert len(h) == 2
    contents = [m.content for m in h]
    assert "recent1" in contents
    assert "recent2" in contents
    assert "old1" not in contents


def test_trim_preserves_system_messages():
    h = ConversationHistory()
    h.add_system("sys")
    h.add_user("u1")
    h.add_assistant("a1")
    h.add_user("u2")
    h.trim(max_messages=2)
    roles = [m.role for m in h]
    assert "system" in roles


def test_trim_invalid_raises():
    h = ConversationHistory()
    with pytest.raises(ValueError):
        h.trim(max_messages=0)


def test_trim_to_one():
    h = ConversationHistory()
    for i in range(5):
        h.add_user(f"msg{i}")
    h.trim(max_messages=1)
    assert len(h) == 1
    assert h[0].content == "msg4"


def test_trim_preserves_relative_order():
    h = ConversationHistory()
    h.add_user("u1")
    h.add_system("sys")
    h.add_assistant("a1")
    h.add_user("u2")
    h.trim(max_messages=3)
    # System is always kept; the two most recent non-system messages survive,
    # all in original relative order.
    assert [(m.role, m.content) for m in h] == [
        ("system", "sys"),
        ("assistant", "a1"),
        ("user", "u2"),
    ]


def test_trim_handles_duplicate_message_objects():
    # The same Message object stored at multiple positions must be trimmed
    # by position, not by object identity.
    h = ConversationHistory()
    shared = Message("user", "shared")
    h = ConversationHistory(
        [
            Message("system", "s"),
            shared,
            Message("user", "mid"),
            shared,
            Message("user", "recent"),
        ]
    )
    h.trim(max_messages=3)
    assert [m.content for m in h] == ["s", "shared", "recent"]


# ---------------------------------------------------------------------------
# to_api_messages
# ---------------------------------------------------------------------------


def test_to_api_messages():
    h = ConversationHistory()
    h.add_system("You are helpful.")
    h.add_user("Hi")
    h.add_assistant("Hello!")
    msgs = h.to_api_messages()
    assert len(msgs) == 3
    assert msgs[0] == {"role": "system", "content": "You are helpful."}
    assert msgs[1] == {"role": "user", "content": "Hi"}
    assert msgs[2] == {"role": "assistant", "content": "Hello!"}


def test_to_api_messages_empty():
    h = ConversationHistory()
    assert h.to_api_messages() == []


# ---------------------------------------------------------------------------
# to_dict / from_dict
# ---------------------------------------------------------------------------


def test_to_dict():
    h = ConversationHistory()
    h.add_user("Hi")
    h.add_assistant("Hello")
    d = h.to_dict()
    assert "messages" in d
    assert len(d["messages"]) == 2


def test_from_dict():
    data = {"messages": [{"role": "user", "content": "Hi"}]}
    h = ConversationHistory.from_dict(data)
    assert len(h) == 1
    assert h[0].role == "user"


def test_roundtrip():
    h = ConversationHistory()
    h.add_system("sys")
    h.add_user("Hi")
    h.add_assistant("Hello")
    h2 = ConversationHistory.from_dict(h.to_dict())
    assert h2.to_api_messages() == h.to_api_messages()


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------


def test_repr():
    h = ConversationHistory()
    h.add_user("test")
    r = repr(h)
    assert "1" in r
