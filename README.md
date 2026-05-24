# llm-conversation-history

Ordered conversation message list with role filtering, sliding-window trim, and LLM API conversion.

Zero dependencies. Works with Anthropic and OpenAI message formats.

## Install

```bash
pip install llm-conversation-history
```

## Quick start

```python
from llm_conversation_history import ConversationHistory

history = ConversationHistory()
history.add_system("You are a helpful assistant.")
history.add_user("What is 2 + 2?")
history.add_assistant("The answer is 4.")
history.add_user("And 3 + 3?")

# Feed directly to an LLM API
messages = history.to_api_messages()
# [{"role": "system", ...}, {"role": "user", ...}, ...]

# Trim to last 10 turns (system messages always preserved)
history.trim(max_messages=10)
```

## Appending messages

```python
history.add_user("content")        # role="user"
history.add_assistant("content")   # role="assistant"
history.add_system("content")      # role="system"
history.add("custom_role", "content")  # any role
```

## Filtering

```python
history.user_messages()       # list[Message]
history.assistant_messages()  # list[Message]
history.system_messages()     # list[Message]
history.by_role("tool")       # list[Message] — any role

history.last()                # last Message or None
history.last_user()           # last user Message or None
history.last_assistant()      # last assistant Message or None
history.last_by_role("tool")  # last Message with that role or None
```

## Collection interface

```python
len(history)    # number of messages
history[0]      # Message at index
history[-1]     # last Message
history[1:]     # slice → list[Message]
list(history)   # all messages in order
```

## trim()

```python
history.trim(max_messages=10)
# Drops oldest non-system messages until len <= max_messages.
# System messages are always kept.
```

## Serialisation

```python
d = history.to_dict()                 # {"messages": [...]}
h2 = ConversationHistory.from_dict(d)
```

## `Message`

```python
m.role       # str
m.content    # str
m.to_dict()  # {"role": ..., "content": ...}
Message.from_dict(d)
```

## License

MIT
