# Atelier Chêne customer request assistant

Answers customer questions from a Mistral document library (RAG) with citations.

## Setup

```bash
pip install mistralai
export MISTRAL_API_KEY="your-api-key"
export LIBRARY_ID="your-library-id"
```

The library ID is visible in the library URL (`https://chat.mistral.ai/libraries/<library_id>`).

## Run

```bash
python agent.py
```

The system prompt is read from `prompt.txt`. Type a question, or `quit` to stop.
Each answer prints its sources, citations, and token usage.
