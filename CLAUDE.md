# Zanjeer

Order negotiation and confirmation chat agent: semester project for the Agentic AI course
(FAST-NUCES). Team: Faizan Raza and M. Sameer Zuberi. Faizan is building it end to end with
Claude; Sameer will clone and set it up later, so setup steps must work from a fresh clone.

- Working plan, phases, decisions and metrics: [docs/PLAN.md](docs/PLAN.md). Read it first.
- Original proposal: [docs/proposal.pdf](docs/proposal.pdf).
- Deadline: around 2026-11-29.

## Stack

- Python 3.13 locally (uv), `requires-python >= 3.11` so Kaggle can install the package.
- LangGraph agent; every LLM is reached through an OpenAI-compatible endpoint
  (Ollama locally, vLLM on Kaggle, Gemini for teacher/customer/judge).
- Base model: Qwen2.5-3B-Instruct (1.5B fallback). Fine-tuning: QLoRA with TRL + PEFT on Kaggle.
- Demo UI: Gradio.

## Commands

```powershell
uv sync                 # install dependencies
uv run pytest           # tests
uv run ruff check .     # lint
uv run ruff format .    # format
```

## Conventions

- Source lives in `src/zanjeer/` (src layout). Scripts in `scripts/`, notebooks in `notebooks/`.
- Configuration comes only from env vars / `.env` via `zanjeer.config.get_settings()`.
  Never hardcode endpoints, model names or keys.
- Hard business rules (price floor, confirmation before placing) are enforced in tool code,
  never only in prompts. Blocked attempts are logged as violations.
- Order state changes only through tools.
- Training-only dependencies (torch, trl, peft, bitsandbytes) are not part of the local env;
  notebooks install them on Kaggle.
- The dev laptop has no NVIDIA GPU (i5-1145G7, 16 GB RAM). Keep local model runs short;
  use Gemini for development and Kaggle for heavy runs.
- Commit only when Faizan asks.
