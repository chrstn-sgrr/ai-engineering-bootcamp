"""Call Claude using your `ant auth login` profile (no API key)."""
import os
import sys

import anthropic

MODEL = os.environ.get("DEMO_MODEL", "claude-opus-5-5")

# Ignore any API key / token in the environment so the SDK falls through
# to the `ant auth login` profile in ~/.config/anthropic/.
for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
    os.environ.pop(var, None)

client = anthropic.Anthropic()
print('[auth: ant login profile (run `ant auth status` for details)]\n')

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
