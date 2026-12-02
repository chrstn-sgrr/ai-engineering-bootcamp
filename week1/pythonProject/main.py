import os
import sys

import anthropic

MODEL = os.environ.get("DEMO_MODEL", "claude-opus-5-5")

# Authenticate with an API key only (no fallback to the `ant auth login` profile).
api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    sys.exit("ANTHROPIC_API_KEY is not set. Run: export ANTHROPIC_API_KEY=sk-ant-...")

client = anthropic.Anthropic(api_key=api_key)
print(f"[auth: API key {api_key[:10]}...{api_key[-4:]}]\n")

prompt = " ".join(sys.argv[1:]) or "Explain tokens in one line."

with client.messages.stream(
    model=MODEL,
    max_tokens=4096,
    messages=[{"role": "user", "content": prompt}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
    final = stream.get_final_message()

if final.stop_reason == "refusal":
    print(f"\n[refused: {final.stop_details.category if final.stop_details else 'unknown'}]")

print(
    f"\n\n[stop_reason={final.stop_reason}  "
    f"input_tokens={final.usage.input_tokens}  "
    f"output_tokens={final.usage.output_tokens}]"
)
