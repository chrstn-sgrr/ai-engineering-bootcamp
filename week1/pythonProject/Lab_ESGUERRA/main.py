import os
import sys
from pathlib import Path

try:
    import readline
except ImportError:
    pass

import anthropic

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"  # week1/.env, whatever folder you run from


def load_env_file(path=ENV_FILE):
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        name, _, value = line.strip().partition("=")
        value = value.strip().strip("\"'")
        if name and not name.startswith("#") and value:
            os.environ.setdefault(name.strip(), value)


load_env_file()
MODEL = "claude-haiku-5-5"

api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
if not api_key:
    sys.exit(f"ANTHROPIC_API_KEY is not set: put it in {ENV_FILE} or export it in your shell")

# Basic version: newer ones run searches through code execution, which not every model supports.
# Costs $10 per 1,000 searches on top of tokens, so cap it per question.
WEB_SEARCH = {"type": "web_search_20250305", "name": "web_search", "max_uses": 3}

client = anthropic.Anthropic(api_key=api_key)
messages = []  # the API is stateless: resend this whole list every turn


def print_sources(content):
    """Print each web page Claude cited, once. The docs require showing citations to the user."""
    sources = {}
    for block in content:
        if block.type == "text":
            for c in block.citations or []:
                if c.type == "web_search_result_location":
                    sources.setdefault(c.url, c.title or c.url)
    if sources:
        print("\n\nSources:")
        for i, (url, title) in enumerate(sources.items(), 1):
            print(f"  {i}. {title} - {url}")


print("Ask away! I can search the web for current info. Type '/clear' to start over, 'exit' to quit.\n")

try:
    while True:
        prompt = input("you> ").strip()
        if prompt.lower() in ("exit", "quit"):
            break
        if not prompt:
            continue
        if prompt.lower() == "/clear":
            messages.clear()
            print("[history cleared]\n")
            continue

        messages.append({"role": "user", "content": prompt})
        print("\nclaude> ", end="", flush=True)
        reply, usages = [], []  # one answer can span several requests if the API pauses it
        try:
            while True:
                # On pause_turn, send the paused reply back unchanged so Claude continues it
                history = (messages + [{"role": "assistant", "content": reply}]) if reply else messages
                with client.messages.stream(
                    model=MODEL, max_tokens=1024, messages=history, tools=[WEB_SEARCH]
                ) as stream:
                    for event in stream:
                        if event.type == "text":
                            print(event.text, end="", flush=True)
                        elif event.type == "content_block_stop" and event.content_block.type == "server_tool_use":
                            print(f"\n[searching: {event.content_block.input.get('query', '')}]\n", flush=True)
                    final = stream.get_final_message()
                reply += final.content
                usages.append(final.usage)
                if final.stop_reason != "pause_turn":
                    break
        except anthropic.APIError as e:
            messages.pop()  # drop the unanswered question so the history stays valid
            print(f"\n[error: {e}]\n")
            continue

        if final.stop_reason == "refusal":
            messages.pop()  # a refusal has no usable content to keep in the history
            category = final.stop_details.category if final.stop_details else "unknown"
            print(f"\n[refused: {category}]\n")
            continue

        # Keep the reply exactly as returned: later turns need the search results' encrypted_content
        messages.append({"role": "assistant", "content": reply})
        print_sources(reply)
        searches = sum(u.server_tool_use.web_search_requests for u in usages if u.server_tool_use)
        print(
            f"\n[in={sum(u.input_tokens for u in usages)} "
            f"out={sum(u.output_tokens for u in usages)} searches={searches}]\n"
        )
except (EOFError, KeyboardInterrupt):
    pass  # Ctrl-D at the prompt, or Ctrl-C anywhere, ends the chat

print("\nThanks for chatting!")
