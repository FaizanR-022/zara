# Zanjeer: Project Plan

Order negotiation and confirmation chat agent for the Agentic AI course.
Original proposal: [proposal.pdf](proposal.pdf). This document is the working plan; where it
differs from the proposal, this document wins.

**Deadline:** about one week, around 2026-11-29. The schedule and scope below are sized for that.

## Goal

A LangGraph chat agent for a generic superstore that understands what a customer wants,
negotiates price within hard limits, summarizes the order, gets explicit confirmation and
places it. We compare a **prompt-only baseline** (Qwen2.5-3B-Instruct) against the same agent
running a **QLoRA fine-tuned** Qwen2.5-3B.

## Architecture decisions

| Decision | Choice | Reason |
|---|---|---|
| LLM access | One OpenAI-compatible client for every role: Ollama locally, vLLM on Kaggle, Gemini via its OpenAI-compatible endpoint | Base, fine-tuned, teacher, customer and judge models swap by config only |
| Fine-tuned serving | vLLM with `--enable-lora` for evaluation; merged GGUF in Ollama for the demo | Base and LoRA compared under identical serving conditions |
| Order state | Pydantic `Order` in LangGraph state, changed only through tools | Deterministic, checkable every turn; slot accuracy is read from tool arguments |
| Hard rules | Enforced in code: prices below floor are rejected; `place_order` requires a shown summary, a later customer reply and an unchanged order | A 3B model cannot be trusted with hard rules. We measure **attempted** violations (blocked calls) |
| Stages | Derived from events, not chosen by the model: greeting → needs → negotiation → summary → confirmation → placed | Reliable stage metrics and a clear demo display |
| Synthetic data | Self-play with real tools: a Gemini teacher drives our real graph while a Gemini customer plays a persona; keep only successful, violation-free conversations | Tool calls and results are real and match the agent's exact format; labels come for free |
| Model roles | Qwen is the model under test. Gemini is teacher, simulated customer and judge | Fine-tuning needs open weights; the supporting roles need a strong, independent model |
| Judge bias | Headline metrics are computed by code; the LLM judge only supplements human ratings | Avoids Gemini favoring a student trained on Gemini outputs |
| Local Python | 3.13 (system install), managed with uv | Local env only needs agent and UI dependencies; training runs on Kaggle's Python |

### Tools

| Tool | Purpose |
|---|---|
| `search_catalog` | Find products by name, category or price |
| `check_stock` | Availability for a quantity plus the earliest delivery date |
| `calculate_price` | Line totals and discounts; flags any price below floor |
| `update_order` | Add, change or remove items, prices and the delivery date in the order state |
| `place_order` | Save the confirmed order (guarded) |

Each catalog product (about 60 across about 6 categories) has `list_price`, `target_price`
(what the seller hopes to get) and `floor_price` (hard minimum).

## Repository layout

```
zanjeer/
├─ data/            catalog.json, generated/, processed/ (train/val/test)
├─ src/zanjeer/     config, llm, catalog, order, tools, prompts
│  ├─ agent/        state, stages, graph
│  ├─ sim/          personas, customer simulator
│  └─ eval/         metrics, judge, runner
├─ scripts/         chat_cli, generate_data, prepare_craigslist, build_dataset, run_eval
├─ notebooks/       finetune_qlora.ipynb, eval_kaggle.ipynb
├─ app/             gradio_app.py
├─ tests/
└─ reports/         eval results, figures, final report
```

## Phases

| # | Phase | Deliverable | Done when |
|---|---|---|---|
| 0 | Setup | uv project, config, CLAUDE.md, this plan, README skeleton | `uv sync`, `pytest` and `ruff` pass |
| 1 | Catalog, order model, tools | Catalog JSON, Pydantic models, 5 tools with guards, unit tests | Every tool and guard covered by tests, no LLM needed |
| 2 | Baseline agent | LangGraph graph, system prompt, stage tracker, violation log, malformed tool-call handling, CLI chat | A full order conversation works with Gemini and with local `qwen2.5:3b` |
| 3 | Simulator and eval harness | Personas with hidden goals, conversation runner, all proposal metrics, LLM judge | Small smoke run produces a metrics table |
| 4 | Dataset | Self-play generation, CraigslistBargains conversion, filtering, 80/10/10 split, spot-check, dataset card | `train/val/test.jsonl` in Qwen tool-calling chat format |
| 5 | Fine-tuning | Kaggle notebook: QLoRA SFT (TRL, assistant-only loss), adapters, GGUF export | Fine-tuned model runs inside the agent |
| 6 | Full evaluation | Kaggle notebook with vLLM serving base + LoRA; offline (test split) and online (simulated customers) | Results tables and plots in `reports/` |
| 7 | Gradio demo and human eval | Chat UI with live order panel, stage and violation log, model switch, rating form | 5 human ratings collected |
| 8 | Final deliverables | Evaluation report, polished README, slides, demo video script | Ready to submit |

### One-week schedule

| Day | Date | Work |
|---|---|---|
| 1 | Sun 22 Nov | Phases 0–1 |
| 2 | Mon 23 Nov | Phases 2–3 |
| 3 | Tue 24 Nov | Phase 4 (start generation early: it is rate-limited) |
| 4 | Wed 25 Nov | Phase 5 |
| 5 | Thu 26 Nov | Phase 6 |
| 6 | Fri 27 Nov | Phase 7 |
| 7 | Sat 28 Nov | Phase 8, buffer |

### Scope for the one-week deadline

- Synthetic dataset: about 500 conversations (stretch: 800).
- CraigslistBargains: about 150 dialogues, negotiation-only turns.
- Online evaluation: 50 simulated conversations per model (stretch: 100).
- Gemini-as-agent reference ceiling: only if time allows.

## Metrics (from the proposal)

| Metric | Definition | Target |
|---|---|---|
| Task success | Order completed and confirmed correctly | ≥ 80% |
| Slot accuracy | Item, quantity, price and date correct vs the customer's goal | ≥ 85% |
| Tool-call accuracy | Correct tool with valid arguments | ≥ 85% |
| Rule violations | Attempted price below floor, or order placed without confirmation | 0 |
| Negotiation result | Deal rate and final price vs seller's target | Better than baseline |
| Efficiency | Average turns to a confirmed order | Fewer than baseline |
| Human rating | Naturalness, helpfulness, fairness (1–5) | ≥ 3.5 average |

## Risks

- **Base 3B tool calling is unreliable.** Expected, and it is the point of the comparison. The
  graph must survive malformed calls, and they are counted.
- **Gemini free-tier rate limits** may slow Phase 4. Fallbacks: smaller dataset, a lighter
  Gemini model, or a few dollars of paid usage.
- **CraigslistBargains** uses a legacy Hugging Face loading script. Fallback: raw JSON from the
  original repository.
- **Local CPU inference is slow** (about 10–20 s per turn on the dev laptop). Development runs
  against Gemini with short local Qwen check-ins; heavy runs go to Kaggle (30 GPU h/week).

## External requirements

| When | What |
|---|---|
| Phase 2 | Ollama installed (autostart disabled) and `ollama pull qwen2.5:3b` |
| Phase 2–3 | Gemini API key in `.env` |
| Phase 5 | Kaggle account with phone verification (GPU access); Hugging Face account optional |
| Phase 7 | 5 human raters; demo video recording |
