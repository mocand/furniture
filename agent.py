"""Atelier Chêne customer request assistant.

Answers questions from the Mistral document library (RAG) with citations.

API choice (verified against mistralai 3.5.0 + docs.mistral.ai):
- The v1 Agents SDK (client.agents.complete) accepts "document_library" tools,
  but has no per-request `temperature` and agent creation with completion_args
  only exists in the still-beta client.beta.agents.create.
- client.chat.complete supports the built-in document_library tool directly,
  along with temperature and client-side history, so we use it here.
"""

import json
import os
import sys

from mistralai.client import Mistral

MODEL = "mistral-medium-latest"
TEMPERATURE = 0.2

# --- Config from environment only (never hardcode secrets) ---
API_KEY = os.environ.get("MISTRAL_API_KEY")
LIBRARY_ID = os.environ.get("LIBRARY_ID")
if not API_KEY:
    sys.exit("Error: set MISTRAL_API_KEY in your environment.")
if not LIBRARY_ID:
    sys.exit("Error: set LIBRARY_ID in your environment.")

# --- System prompt from prompt.txt ---
PROMPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt.txt")
with open(PROMPT_PATH, encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

client = Mistral(api_key=API_KEY)

# --- Built-in document library tool connected to our library ---
tools = [{
    "type": "document_library",
    "library_ids": [LIBRARY_ID],
}]

def render_answer(choice):
    """Extract (text, citations) from a choice.

    With the built-in document_library tool the API answers server-side:
    choice.messages holds [assistant(tool_call), tool(results), assistant(final)].
    The final message content is a list of text/reference chunks; reference ids
    map to document titles inside the tool result messages.
    """
    msgs = getattr(choice, "messages", None) or [choice.message]
    final = msgs[-1]

    # Map reference id -> source title, from the tool result messages
    id_to_title = {}
    for m in msgs:
        if getattr(m, "role", None) == "tool" and isinstance(m.content, str):
            try:
                results = json.loads(m.content)
            except ValueError:
                continue
            for ref_id, info in results.items():
                if isinstance(info, dict) and info.get("title"):
                    id_to_title[ref_id] = info["title"]

    texts, ref_ids = [], []
    content = final.content
    if isinstance(content, str):
        texts.append(content)
    else:
        for chunk in content:
            if getattr(chunk, "type", None) == "text":
                texts.append(chunk.text)
            elif getattr(chunk, "type", None) == "reference":
                ref_ids.extend(getattr(chunk, "reference_ids", []) or [])

    citations = [id_to_title.get(r, r) for r in dict.fromkeys(ref_ids)]
    return "\n".join(texts), citations, final

messages = [{"role": "system", "content": SYSTEM_PROMPT}]

print("Atelier Chêne assistant ready. Type a question, or 'quit' to stop.\n")
while True:
    try:
        question = input("You: ").strip()
    except EOFError:
        break
    if not question:
        continue
    if question.lower() in {"quit", "exit"}:
        break

    messages.append({"role": "user", "content": question})

    r = client.chat.complete(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=TEMPERATURE,
    )
    text, citations, final = render_answer(r.choices[0])
    messages.append({"role": "assistant", "content": text})

    print(f"\nAssistant: {text}")
    if citations:
        print("Citations: " + "; ".join(citations))

    u = r.usage
    print(f"Tokens: prompt={u.prompt_tokens}, completion={u.completion_tokens}, "
          f"total={u.total_tokens}\n")

print("Bye!")
