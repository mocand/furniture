"""Atelier Chêne customer request assistant.

Answers questions from the Mistral document library (RAG) with citations.

Retrieval is client-side: the script reads the library's documents through the
Libraries API, embeds text chunks with mistral-embed (cached in
.library_index.json), and sends only the top-k most relevant chunks to
chat.completions. No built-in tools are involved, so a typical question sends
a few relevant passages instead of any bulk library content.
"""

import json
import math
import os
import re
import sys

from mistralai.client import Mistral

MODEL = "mistral-medium-latest"
EMBED_MODEL = "mistral-embed"
TEMPERATURE = 0.2
TOP_K = 3
CHUNK_CHARS = 700
CHUNK_OVERLAP = 150
EMBED_BATCH = 32

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_PATH = os.path.join(BASE_DIR, ".library_index.json")
PROMPT_PATH = os.path.join(BASE_DIR, "prompt.txt")

# --- Config from environment only (never hardcode secrets) ---
API_KEY = os.environ.get("MISTRAL_API_KEY")
LIBRARY_ID = os.environ.get("LIBRARY_ID")
if not API_KEY:
    sys.exit("Error: set MISTRAL_API_KEY in your environment.")
if not LIBRARY_ID:
    sys.exit("Error: set LIBRARY_ID in your environment.")

# --- System prompt from prompt.txt ---
with open(PROMPT_PATH, encoding="utf-8") as f:
    SYSTEM_PROMPT = f.read()

RETRIEVAL_INSTRUCTIONS = (
    "Answer using only the library passages supplied in the user message. "
    "Cite each source by its document filename in square brackets, "
    "for example [03-returns-policy.md]. "
    "If the passages do not contain the answer, say so."
)

client = Mistral(api_key=API_KEY)


def chunk_text(text, size=CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


def embed(texts):
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        resp = client.embeddings.create(model=EMBED_MODEL, inputs=batch)
        ordered = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
        vectors.extend(d.embedding for d in ordered)
    return vectors


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


def load_index():
    """Return [{'document': name, 'text': chunk, 'embedding': vector}].

    The embedding cache is reused while the library's documents are unchanged
    (same ids and last_processed_at values), and rebuilt otherwise.
    """
    docs = client.beta.libraries.documents.list(library_id=LIBRARY_ID).data
    signature = [[d.id, str(d.last_processed_at)] for d in docs]
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("signature") == signature:
            return cache["chunks"]

    chunks, texts = [], []
    for d in docs:
        if getattr(d, "process_status", None) not in (None, "done", "Completed"):
            continue
        content = client.beta.libraries.documents.text_content(
            library_id=LIBRARY_ID, document_id=d.id
        ).text
        for chunk in chunk_text(content):
            chunks.append({"document": d.name, "text": chunk})
            texts.append(chunk)
    for chunk, vector in zip(chunks, embed(texts)):
        chunk["embedding"] = vector
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump({"signature": signature, "chunks": chunks}, f)
    return chunks


def retrieve(index, question, k=TOP_K):
    query_vector = embed([question])[0]
    scored = sorted(
        index,
        key=lambda c: cosine(query_vector, c["embedding"]),
        reverse=True,
    )
    return scored[:k]


def build_user_message(question, passages):
    parts = ["Library passages retrieved for this question:"]
    for i, p in enumerate(passages, 1):
        parts.append(f"[{i}] {p['document']}\n{p['text']}")
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def main():
    index = load_index()
    print(f"Indexed {len(index)} chunks from library {LIBRARY_ID}.")
    print("Atelier Chêne assistant ready. Type a question, or 'quit' to stop.\n")
    history = []
    while True:
        try:
            question = input("You: ").strip()
        except EOFError:
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            break

        passages = retrieve(index, question)
        r = client.chat.complete(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT + "\n\n" + RETRIEVAL_INSTRUCTIONS,
                },
                *history,
                {"role": "user", "content": build_user_message(question, passages)},
            ],
            temperature=TEMPERATURE,
        )
        text = r.choices[0].message.content
        if not isinstance(text, str):
            text = "".join(
                c.text for c in text if getattr(c, "type", None) == "text"
            )
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": text})

        print(f"\nAssistant: {text}")
        sources = list(dict.fromkeys(p["document"] for p in passages))
        print("Sources: " + "; ".join(sources))
        cited = [
            name
            for group in re.findall(r"\[([^\[\]]+)\]", text)
            for name in re.findall(r"[\w][\w .()'-]*\.md", group)
        ]
        citations = list(dict.fromkeys(cited)) or sources
        print("Citations: " + "; ".join(citations))

        u = r.usage
        print(f"Tokens: prompt={u.prompt_tokens}, completion={u.completion_tokens}, "
              f"total={u.total_tokens}\n")

    print("Bye!")


main()
