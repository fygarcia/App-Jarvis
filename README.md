# JARVIS – Local AI Assistant

JARVIS is a local-first, multi-agent AI assistant designed to run primarily on self-hosted hardware. The current repository contains the first experimental skeleton that wires a LangGraph-based orchestrator to a single Summarization agent backed by Ollama.

## Current Capabilities (Nov 2025)
- LangGraph workflow with two nodes (`parse_input`, `route_task`) that invokes a local LLM to classify user intents.
- Summarization agent that forwards text to an Ollama-served model (defaults to `llama3:8b-instruct-q4_K_M`) and returns the generated summary.
- CLI prototype (`main.py`) that demonstrates a single-turn interaction.

## Repository Layout
- `core/orchestrator.py` – LangGraph state machine, intent schema, and task router.
- `agents/summarization_agent.py` – Simple wrapper around Ollama’s chat API.
- `main.py` – Minimal CLI harness for manual testing.
- `Product Requirements Document (PRD).txt` – Detailed product goals and roadmap.

## Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/) running locally with at least one model pulled (defaults can be overridden via environment variables).
- Optional: `.env` file for configuration (see below).

## Setup
1. `python -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`

## Configuration
Create `.env` (or export the variables) with:
```env
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3:8b-instruct-q4_K_M
```

## Running the Prototype
```bash
python main.py
```
The script sends a hard-coded prompt through the orchestrator. Replace the sample text inside `main.py` for ad‑hoc tests. The process will attempt to connect to the Ollama host specified above.

## Development Status & Known Gaps
- Only the Summarization task is implemented; other intents (`search`, `query_memory`) return a placeholder message.
- No long- or short-term memory layers yet; LangGraph state currently stores only the latest request/response.
- No MCP services, planner, or tool registry; the orchestrator dispatches directly to Python agents.
- Error handling is minimal and assumes a healthy local Ollama deployment.

## Near-Term Roadmap (high level)
1. **Stabilize core infrastructure** – add configuration management, logging setup, and dependency injection for multiple LLM backends.
2. **Memory foundation** – introduce a memory manager module (STM via LangGraph state, LTM via Supabase/Postgres + pgvector) with CRUD/semantic search APIs.
3. **Model routing** – wrap local (20B reasoning + 8B instruct) and hosted (ChatGPT/Gemini/Grok) models behind a selection policy that considers task type, latency, and cost.
4. **Skill/MCP lifecycle** – create a registry for available MCP servers, enable the assistant to scaffold new FastAPI MCP services, and store the resulting capabilities in memory for future self-improvement.
5. **Planning layer** – implement a higher-level “Executive” node that performs reflection, leverages past successes/failures, and decomposes complex objectives into agent/MCP calls.

See the PRD for the detailed multi-phase plan and design decisions.
