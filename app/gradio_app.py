"""Gradio demo: chat with Zara, watch the live order, and collect human ratings.

    uv run python app/gradio_app.py            # http://127.0.0.1:7860
    uv run python app/gradio_app.py --share    # also create a public link for remote raters

App logic (sessions, panel formatting, log records) lives in plain functions so it can be
tested without a browser; `build_demo` only wires them to Gradio components.

Logs (all JSON Lines under runs/):
    orders.jsonl               placed orders (written by the place_order tool)
    demo_conversations.jsonl   finished conversations; a conversation can be logged again
                               after more turns, so the latest record per conversation_id wins
    human_ratings.jsonl        rating form submissions with the full transcript
"""

import argparse
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from zanjeer.agent import Agent, Conversation
from zanjeer.agent.stages import STAGES, Stage
from zanjeer.config import PROJECT_ROOT, Role, get_settings
from zanjeer.llm import ChatClient, make_chat_model
from zanjeer.order import Order
from zanjeer.tools import JsonlOrderStore, money

RUNS_DIR = PROJECT_ROOT / "runs"
ORDERS_FILE = "orders.jsonl"
CONVERSATIONS_FILE = "demo_conversations.jsonl"
RATINGS_FILE = "human_ratings.jsonl"
RATING_CRITERIA = ("naturalness", "helpfulness", "fairness")

BASELINE = "Baseline (Qwen2.5-3B)"
FINETUNED = "Fine-tuned (Zanjeer LoRA)"
GEMINI = "Gemini (reference)"


# ---------------------------------------------------------------------------
# Model presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPreset:
    label: str
    role: Role  # endpoint (base URL and key) comes from this role's config
    model: str


def model_presets() -> dict[str, ModelPreset]:
    settings = get_settings()
    presets = [
        ModelPreset(BASELINE, "agent", settings.demo_baseline_model),
        ModelPreset(FINETUNED, "agent", settings.demo_finetuned_model),
        ModelPreset(GEMINI, "teacher", settings.llm("teacher").models[0]),
    ]
    return {p.label: p for p in presets}


def make_preset_model(preset: ModelPreset) -> ChatClient:
    # Fail fast in a live demo; the error is shown in the chat.
    return make_chat_model(preset.role, model=preset.model, timeout=120, max_retries=2)


LLMFactory = Callable[[ModelPreset], Any]


# ---------------------------------------------------------------------------
# Session state (one per browser session, kept in gr.State)
# ---------------------------------------------------------------------------


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _describe(exc: Exception, limit: int = 200) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass
class DemoSession:
    preset: ModelPreset
    conversation: Conversation | None  # None when the model could not be set up
    runs_dir: Path = RUNS_DIR
    setup_error: str | None = None
    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: str = field(default_factory=_now)
    chat: list[dict] = field(default_factory=list)  # gr.Chatbot messages
    trace: list[dict] = field(default_factory=list)  # tool activity of the last turn
    errors: list[str] = field(default_factory=list)
    logged_turns: int = 0
    rated: bool = False

    @property
    def turns(self) -> int:
        return self.conversation.session.user_turns if self.conversation else 0

    @property
    def stage(self) -> Stage:
        return self.conversation.stage if self.conversation else "greeting"

    @property
    def order(self) -> Order:
        return self.conversation.session.order if self.conversation else Order()

    @property
    def order_id(self) -> str | None:
        return self.conversation.session.placed_order_id if self.conversation else None

    @property
    def violations(self) -> list[dict]:
        if self.conversation is None:
            return []
        return [v.model_dump() for v in self.conversation.session.violations]


def start_session(
    preset: ModelPreset,
    llm_factory: LLMFactory = make_preset_model,
    runs_dir: Path = RUNS_DIR,
    today: date | None = None,
) -> DemoSession:
    """Create a fresh conversation; a setup failure is kept on the session, not raised."""
    try:
        agent = Agent(llm=llm_factory(preset), store=JsonlOrderStore(runs_dir / ORDERS_FILE))
        return DemoSession(preset, agent.new_conversation(today), runs_dir=runs_dir)
    except Exception as exc:
        error = f"Could not set up {preset.label} ({_describe(exc)})."
        return DemoSession(preset, None, runs_dir=runs_dir, setup_error=error)


def send_message(ds: DemoSession, text: str) -> DemoSession:
    """Send one customer message; model errors become a chat message instead of a crash."""
    text = text.strip()
    if not text:
        return ds
    ds.chat.append({"role": "user", "content": text})
    if ds.conversation is None:
        ds.chat.append({"role": "assistant", "content": f"**Error:** {ds.setup_error}"})
        return ds

    convo = ds.conversation
    start = len(convo.messages)
    was_placed = ds.order_id is not None
    try:
        reply = convo.send(text)
    except Exception as exc:
        ds.errors.append(_describe(exc))
        ds.trace = []
        ds.chat.append(
            {
                "role": "assistant",
                "content": f"**Error:** the model did not respond ({_describe(exc)}). "
                "Check that the model endpoint is running, then send your message again.",
            }
        )
        return ds

    ds.trace = turn_trace(convo.messages[start + 1 :]) + rejected_outputs(ds)
    ds.chat.append({"role": "assistant", "content": reply or "(no reply)"})
    if ds.order_id and not was_placed:
        log_conversation(ds)
    return ds


def end_session(ds: DemoSession | None) -> None:
    """Log the transcript of a conversation that is being replaced or closed."""
    if ds is not None:
        log_conversation(ds)


# ---------------------------------------------------------------------------
# Agent trace
# ---------------------------------------------------------------------------


def _parse_json(text: Any) -> Any:
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def turn_trace(messages: list[BaseMessage]) -> list[dict]:
    """Tool calls and tool results among the messages added in one turn."""
    entries: list[dict] = []
    for m in messages:
        if isinstance(m, AIMessage):
            for c in m.tool_calls:
                entries.append({"type": "call", "name": c["name"], "args": c["args"]})
        elif isinstance(m, ToolMessage):
            entries.append({"type": "result", "name": m.name, "content": _parse_json(m.content)})
    return entries


def rejected_outputs(ds: DemoSession) -> list[dict]:
    """Model outputs the graph rejected and retried during the current turn."""
    if ds.conversation is None:
        return []
    return [
        {"type": "retry", "problem": e.error_type, "content": e.args.get("content", "")}
        for e in ds.conversation.session.events
        if e.name == "<model_output>" and e.turn == ds.turns
    ]


def _json_block(value: Any, limit: int = 800) -> str:
    text = json.dumps(value, indent=2, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[:limit] + "\n..."
    return f"```json\n{text}\n```"


def format_trace(trace: list[dict]) -> str:
    if not trace:
        return "_No tool calls this turn._"
    parts = []
    for e in trace:
        if e["type"] == "call":
            parts.append(f"**→ {e['name']}**\n{_json_block(e['args'])}")
        elif e["type"] == "result":
            failed = isinstance(e["content"], dict) and "error" in e["content"]
            label = "rejected" if failed else "result"
            parts.append(f"**← {e['name']}** ({label})\n{_json_block(e['content'])}")
        else:
            parts.append(f"**Retried:** model output was a `{e['problem']}`")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Side panel formatting
# ---------------------------------------------------------------------------

ORDER_HEADERS = ["Item", "Qty", "List price", "Agreed price", "Line total"]


def order_rows(order: Order) -> list[list]:
    return [
        [i.name, i.quantity, money(i.list_price), money(i.unit_price), money(i.line_total)]
        for i in order.items
    ]


def order_markdown(ds: DemoSession) -> str:
    order = ds.order
    if order.is_empty:
        table = "_No items yet._"
    else:
        lines = [
            "| " + " | ".join(ORDER_HEADERS) + " |",
            "|---|--:|--:|--:|--:|",
            *(
                "| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |"
                for row in order_rows(order)
            ),
        ]
        table = "\n".join(lines)

    delivery = order.delivery_date.strftime("%a %d %b %Y") if order.delivery_date else "_not set_"
    parts = [table, f"**Delivery:** {delivery}", f"**Total:** {money(order.total)}"]
    if order.discount:
        pct = 100 * order.discount / order.list_total
        parts[-1] += f" · **Savings:** {money(order.discount)} ({pct:.1f}%)"
    if ds.order_id:
        parts.append(f"**Order placed:** `{ds.order_id}`")
    return "\n\n".join(parts)


def stage_html(stage: Stage) -> str:
    current = STAGES.index(stage)
    steps = []
    for n, name in enumerate(STAGES):
        status = "done" if n < current else "current" if n == current else "todo"
        steps.append(
            f'<div class="zj-step zj-{status}"><div class="zj-dot">{n + 1}</div>'
            f'<div class="zj-label">{escape(name.capitalize())}</div></div>'
        )
    return f'<div class="zj-stages">{"".join(steps)}</div>'


_VIOLATION_LABELS = {
    "price_below_floor": "Price below floor",
    "place_without_summary": "Placed without summary",
    "place_after_order_changed": "Placed after order changed",
    "place_without_customer_reply": "Placed without customer reply",
}


def violations_markdown(ds: DemoSession) -> str:
    if not ds.violations:
        return "_None so far._"
    lines = [
        f"- **{_VIOLATION_LABELS.get(v['kind'], v['kind'])}** (turn {v['turn']}): {v['detail']}"
        for v in ds.violations
    ]
    return "Blocked by the tools:\n\n" + "\n".join(lines)


def session_info(ds: DemoSession) -> str:
    return f"Model: `{ds.preset.model}` · Turns: {ds.turns} · Conversation `{ds.conversation_id}`"


# ---------------------------------------------------------------------------
# Logging and human ratings
# ---------------------------------------------------------------------------


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _base_record(ds: DemoSession) -> dict:
    return {
        "timestamp": _now(),
        "conversation_id": ds.conversation_id,
        "model_preset": ds.preset.label,
        "model": ds.preset.model,
        "order_placed": ds.order_id is not None,
        "order_id": ds.order_id,
        "turns": ds.turns,
        "violations": ds.violations,
    }


def conversation_record(ds: DemoSession) -> dict:
    assert ds.conversation is not None
    return {
        **_base_record(ds),
        "started_at": ds.started_at,
        "stage": ds.stage,
        "order": ds.order.view(),
        "errors": ds.errors,
        "transcript": ds.conversation.to_openai_messages(),
    }


def log_conversation(ds: DemoSession) -> bool:
    """Append the transcript if there are turns not logged yet. Returns True if written."""
    if ds.conversation is None or ds.turns <= ds.logged_turns:
        return False
    append_jsonl(ds.runs_dir / CONVERSATIONS_FILE, conversation_record(ds))
    ds.logged_turns = ds.turns
    return True


def _score(value: Any) -> int:
    score = round(float(value))
    if not 1 <= score <= 5:
        raise ValueError(f"rating {value} is not between 1 and 5")
    return score


def rating_record(
    ds: DemoSession, ratings: dict[str, Any], rater: str = "", comment: str = ""
) -> dict:
    assert ds.conversation is not None
    return {
        **_base_record(ds),
        "rater": rater.strip() or None,
        "ratings": {name: _score(ratings[name]) for name in RATING_CRITERIA},
        "comment": comment.strip(),
        "transcript": ds.conversation.to_openai_messages(),
    }


def submit_rating(
    ds: DemoSession | None,
    naturalness: float,
    helpfulness: float,
    fairness: float,
    rater: str = "",
    comment: str = "",
) -> str:
    """Save one rating for the current conversation and return a status message."""
    if ds is None or ds.conversation is None or ds.turns == 0:
        return "Chat with Zara first, then rate the conversation."
    if ds.rated:
        return "This conversation is already rated. Start a new conversation to rate another."
    ratings = {"naturalness": naturalness, "helpfulness": helpfulness, "fairness": fairness}
    try:
        record = rating_record(ds, ratings, rater or "", comment or "")
    except ValueError as exc:
        return f"Could not save the rating: {exc}."
    append_jsonl(ds.runs_dir / RATINGS_FILE, record)
    ds.rated = True
    log_conversation(ds)
    return f"Thanks! Your rating for conversation `{ds.conversation_id}` was saved."


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

THEME = gr.themes.Soft(primary_hue="teal", secondary_hue="amber")

CSS = """
.zj-stages { display: flex; gap: 4px; }
.zj-step { flex: 1; text-align: center; }
.zj-dot {
  width: 28px; height: 28px; line-height: 28px; margin: 0 auto 4px; border-radius: 50%;
  font-size: 13px; font-weight: 600;
  border: 2px solid var(--border-color-primary); color: var(--body-text-color-subdued);
}
.zj-label { font-size: 12px; color: var(--body-text-color-subdued); }
.zj-done .zj-dot {
  background: var(--color-accent); border-color: var(--color-accent); color: white;
}
.zj-current .zj-dot { border-color: var(--color-accent); color: var(--color-accent); }
.zj-current .zj-label { color: var(--body-text-color); font-weight: 600; }
"""

DESCRIPTION = """\
# Zanjeer: order negotiation agent
Chat with **Zara**, the order assistant of Zanjeer Superstore. Ask for products, haggle over \
the price and confirm your order. Business rules are enforced in code: Zara cannot sell below a \
product's floor price or place an order you have not confirmed. Blocked attempts appear under \
*Violations*.
"""

EXAMPLES = [
    "Hi! I need 2 dozen eggs and a 5 kg bag of basmati rice.",
    "Can you give me a better price if I buy 10 packs of green tea?",
    "Please deliver it the day after tomorrow.",
]


def build_demo(
    llm_factory: LLMFactory = make_preset_model,
    runs_dir: Path = RUNS_DIR,
    presets: dict[str, ModelPreset] | None = None,
) -> gr.Blocks:
    presets = presets or model_presets()
    labels = list(presets)

    def start(label: str) -> DemoSession:
        return start_session(presets[label], llm_factory, runs_dir)

    def view(ds: DemoSession) -> tuple:
        return (
            ds.chat,
            session_info(ds),
            stage_html(ds.stage),
            order_markdown(ds),
            violations_markdown(ds),
            format_trace(ds.trace),
        )

    def restart(ds: DemoSession | None, label: str) -> tuple:
        end_session(ds)
        new = start(label)
        if new.setup_error:
            new.chat.append({"role": "assistant", "content": f"**Error:** {new.setup_error}"})
        return (new, *view(new), "")

    def on_send(text: str, ds: DemoSession | None, label: str):
        ds = ds or start(label)
        if not text.strip():
            yield ("", ds, *view(ds))
            return
        pending = [*ds.chat, {"role": "user", "content": text.strip()}]
        yield ("", ds, pending, *view(ds)[1:])
        send_message(ds, text)
        yield ("", ds, *view(ds))

    with gr.Blocks(title="Zanjeer: Zara order agent") as demo:
        state = gr.State(None, delete_callback=end_session)
        gr.Markdown(DESCRIPTION)

        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                with gr.Row(equal_height=True):
                    model = gr.Dropdown(labels, value=labels[0], label="Model", scale=3)
                    new_btn = gr.Button("New conversation", variant="secondary", scale=1)
                info = gr.Markdown()
                chatbot = gr.Chatbot(
                    label="Zara",
                    height=520,
                    placeholder="Say hi to Zara to start an order.",
                )
                with gr.Row(equal_height=True):
                    msg = gr.Textbox(
                        placeholder="Type your message and press Enter",
                        show_label=False,
                        scale=5,
                        autofocus=True,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)
                gr.Examples(EXAMPLES, inputs=[msg], label="Try")

            with gr.Column(scale=2):
                gr.Markdown("### Stage")
                stage = gr.HTML()
                gr.Markdown("### Order")
                order = gr.Markdown()
                gr.Markdown("### Violations")
                violations = gr.Markdown()
                with gr.Accordion("Agent trace (this turn)", open=False):
                    trace = gr.Markdown()

        with gr.Accordion("Rate this conversation", open=True):
            gr.Markdown(
                "When you are done chatting, rate Zara from 1 (poor) to 5 (excellent). "
                "The full transcript is saved with your rating."
            )
            with gr.Row():
                naturalness = gr.Slider(
                    1, 5, value=3, step=1, label="Naturalness", info="Did it read like a person?"
                )
                helpfulness = gr.Slider(
                    1, 5, value=3, step=1, label="Helpfulness", info="Did it get your order right?"
                )
                fairness = gr.Slider(
                    1, 5, value=3, step=1, label="Fairness", info="Was the negotiation fair?"
                )
            with gr.Row():
                rater = gr.Textbox(label="Your name (optional)", scale=1)
                comment = gr.Textbox(label="Comment (optional)", lines=2, scale=3)
            submit = gr.Button("Submit rating", variant="primary")
            rating_status = gr.Markdown()

        panels = [chatbot, info, stage, order, violations, trace]
        session_outputs = [state, *panels, rating_status]

        demo.load(restart, inputs=[state, model], outputs=session_outputs)
        new_btn.click(restart, inputs=[state, model], outputs=session_outputs)
        model.input(restart, inputs=[state, model], outputs=session_outputs)
        for event in (msg.submit, send_btn.click):
            # One shared queue: Enter and Send never run two turns at once.
            event(
                on_send,
                inputs=[msg, state, model],
                outputs=[msg, state, *panels],
                concurrency_id="chat",
            )
        submit.click(
            submit_rating,
            inputs=[state, naturalness, helpfulness, fairness, rater, comment],
            outputs=[rating_status],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Zanjeer Gradio demo")
    parser.add_argument("--share", action="store_true", help="also create a public Gradio link")
    args = parser.parse_args()
    build_demo().queue().launch(
        server_name="127.0.0.1", server_port=7860, share=args.share, theme=THEME, css=CSS
    )


if __name__ == "__main__":
    main()
