"""Extensive Claude API examples.

Usage:
    .venv/bin/python examples.py            # run every example
    .venv/bin/python examples.py tools json # run only the named examples
    .venv/bin/python examples.py --list     # list example names

Auth: anthropic.Anthropic() uses ANTHROPIC_API_KEY if set, otherwise your
`ant auth login` profile.
"""
import json
import os
import sys

import anthropic

MODEL = os.environ.get("DEMO_MODEL", "claude-opus-5-5")
client = anthropic.Anthropic()


def text_of(message) -> str:
    """Join all text blocks in a response (skips thinking / tool_use blocks)."""
    return "".join(b.text for b in message.content if b.type == "text")


def usage_line(message) -> str:
    u = message.usage
    return f"[stop_reason={message.stop_reason} in={u.input_tokens} out={u.output_tokens}]"


# 1. Basic request with a system prompt
def basic():
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system="You are a concise assistant. Answer in one sentence.",
        messages=[{"role": "user", "content": "What is the capital of Japan?"}],
    )
    print(text_of(response))
    print(usage_line(response))


# 2. Streaming: print text as it arrives
def streaming():
    with client.messages.stream(
        model=MODEL,
        max_tokens=16000,
        messages=[{"role": "user", "content": "Write a haiku about Python."}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
        final = stream.get_final_message()
    print("\n" + usage_line(final))


# 3. Multi-turn conversation: the API is stateless, so resend the history
def multi_turn():
    messages = [{"role": "user", "content": "My favorite color is teal. Remember it."}]
    first = client.messages.create(model=MODEL, max_tokens=16000, messages=messages)
    print("Claude:", text_of(first))

    messages.append({"role": "assistant", "content": first.content})
    messages.append({"role": "user", "content": "What is my favorite color?"})
    second = client.messages.create(model=MODEL, max_tokens=16000, messages=messages)
    print("Claude:", text_of(second))


# 4. Thinking + effort: show a summary of Claude's reasoning
def thinking():
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": "high"},  # low | medium | high | xhigh | max
        messages=[{
            "role": "user",
            "content": "A bat and a ball cost $1.10. The bat costs $1.00 more than the ball. "
                       "How much is the ball?",
        }],
    )
    for block in response.content:
        if block.type == "thinking" and block.thinking:
            print("Thinking summary:", block.thinking.strip()[:500])
        elif block.type == "text":
            print("Answer:", block.text)
    print(usage_line(response))


# 5. Tool use: Claude calls your Python functions in a loop
def get_weather(city: str) -> str:
    fake = {"paris": "18°C, cloudy", "tokyo": "24°C, sunny", "manila": "31°C, humid"}
    return fake.get(city.lower(), f"No data for {city}")


def calculate(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        raise ValueError("Only basic arithmetic is allowed")
    return str(eval(expression))  # safe: input restricted to arithmetic characters


TOOL_FUNCS = {"get_weather": get_weather, "calculate": calculate}
TOOLS = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
    {
        "name": "calculate",
        "description": "Evaluate a basic arithmetic expression, e.g. '(31 - 18) * 2'.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
]


def tools():
    messages = [{
        "role": "user",
        "content": "What's the weather in Paris and Manila? "
                   "Then calculate the temperature difference between them.",
    }]
    while True:
        response = client.messages.create(
            model=MODEL, max_tokens=16000, tools=TOOLS, messages=messages
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            break

        # Run every tool call, then send all results back in ONE user message
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"  -> {block.name}({json.dumps(block.input)})")
            try:
                output = TOOL_FUNCS[block.name](**block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            except Exception as e:
                results.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": f"Error: {e}", "is_error": True,
                })
        messages.append({"role": "user", "content": results})

    print(text_of(response))
    print(usage_line(response))


# 6. Structured output: guaranteed-valid JSON matching a schema
def json_output():
    response = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        messages=[{
            "role": "user",
            "content": "Extract: Maria Santos (maria@example.com) wants the Pro plan "
                       "and is interested in the API and webhooks.",
        }],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "email": {"type": "string"},
                        "plan": {"type": "string"},
                        "interests": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "email", "plan", "interests"],
                    "additionalProperties": False,
                },
            }
        },
    )
    data = json.loads(text_of(response))
    print(json.dumps(data, indent=2))


# 7. Token counting: measure input size before sending (free)
def count_tokens():
    count = client.messages.count_tokens(
        model=MODEL,
        messages=[{"role": "user", "content": "How many tokens is this sentence?"}],
    )
    print(f"Input tokens: {count.input_tokens}")


# 8. Error handling: most specific exception first
def errors():
    try:
        client.messages.create(
            model="claude-does-not-exist",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
    except anthropic.NotFoundError as e:
        print(f"NotFoundError (bad model name): {e.message}")
    except anthropic.AuthenticationError:
        print("AuthenticationError: check your API key / ant login")
    except anthropic.RateLimitError:
        print("RateLimitError: slow down and retry")
    except anthropic.APIStatusError as e:
        print(f"APIStatusError {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        print("APIConnectionError: network problem")


# 9. Refusals with automatic server-side fallback
def refusal_fallback():
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if MODEL declines, the API retries on a suitable fallback model
        messages=[{"role": "user", "content": "Give me one tip for writing clean Python."}],
    )
    if response.stop_reason == "refusal":
        category = response.stop_details.category if response.stop_details else "unknown"
        print(f"Refused (category: {category})")
    else:
        print(text_of(response))
    print(f"Served by: {response.model}")


EXAMPLES = {
    "basic": basic,
    "streaming": streaming,
    "multi_turn": multi_turn,
    "thinking": thinking,
    "tools": tools,
    "json": json_output,
    "count_tokens": count_tokens,
    "errors": errors,
    "refusal_fallback": refusal_fallback,
}


def main():
    args = sys.argv[1:]
    if args == ["--list"]:
        print("\n".join(EXAMPLES))
        return
    names = args or list(EXAMPLES)
    unknown = [n for n in names if n not in EXAMPLES]
    if unknown:
        sys.exit(f"Unknown example(s): {', '.join(unknown)}. Try --list.")

    for name in names:
        print(f"\n{'=' * 20} {name} {'=' * 20}")
        EXAMPLES[name]()


if __name__ == "__main__":
    main()
