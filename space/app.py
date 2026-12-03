"""Hugging Face Space: clean a pinned dataset sample with Opami Protect and score it.

The same flow as the notebook. The Space has no key of its own: each visitor
pastes their own Opami Protect key, which is used for that one click and then
dropped. It is not stored, logged or shown. A failure is shown as its error type and message
with the key replaced, never as a traceback in the Space log. Each row is one paid API call on
the visitor's key, so one click cleans at most MAX_ROWS rows.
"""

from __future__ import annotations

from opami_recipe import DATASET, REVISION, clean, format_counts, format_examples, format_scores, load_sample, score

MAX_ROWS = 50
NEED_KEY = "Paste your Opami API key above. Get one at console.opami.ai."

INTRO = f"""\
# Clean a Hugging Face dataset with Opami Protect

Loads the first rows of [`{DATASET}`](https://huggingface.co/datasets/{DATASET}) \
(Apache-2.0, synthetic, commit `{REVISION[:7]}`), runs `Dataset.map()` with \
`client.protect(...)` on the text column, and checks the result against the dataset's PII labels.

**Precision** is the share of redacted spans that overlap a labelled PII span. **Recall** is the \
share of labelled spans fully redacted. The labels are incomplete, so precision is a lower bound.

**Your key:** paste your own Opami Protect key (create one at [console.opami.ai](https://console.opami.ai)). \
It is used for this click only and is not stored or logged. Every row is one paid call on your key.

**Placeholders are pseudonymisation, not anonymity.** Anything missed stays in the text, and the \
rest of the text can still identify a person."""


def safe_error(exc: Exception, key: str) -> str:
    """The error type and message, with the key replaced if it appears."""
    message = f"{type(exc).__name__}: {exc}"
    return message.replace(key, "[your key]") if key else message


def run(n_rows: float, api_key: str | None) -> tuple[str, str, str]:
    """Clean the first `n_rows` rows with the visitor's key; return counts, scores and examples."""
    key = (api_key or "").strip()
    if not key:
        return (NEED_KEY, "", "")
    # Every failure comes back as text. Gradio prints a traceback for any exception that
    # leaves run(), and on a public Space anyone can read that log.
    try:
        from opami_protect import OpamiProtect

        n = max(1, min(int(n_rows), MAX_ROWS))
        ds = load_sample(n)
        # Always pass api_key=: without it the SDK would fall back to an environment key.
        with OpamiProtect(api_key=key) as client:
            cleaned = clean(ds, client)
        report = score(ds, cleaned)
        return format_counts(report), format_scores(report), format_examples(report, cleaned)
    except Exception as exc:
        return (safe_error(exc, key), "", "")


def build_ui():  # type: ignore[no-untyped-def]
    import gradio as gr

    with gr.Blocks(title="Clean a dataset with Opami Protect") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            rows = gr.Slider(1, MAX_ROWS, value=20, step=1, label="Rows from the pinned sample")
            key = gr.Textbox(type="password", label="Your Opami API key", placeholder="opk_...", value="")
        button = gr.Button("Clean and score", variant="primary")
        counts = gr.Textbox(label="Before/after counts", lines=20)
        scores = gr.Textbox(label="Precision and recall", lines=4)
        examples = gr.Textbox(label="Misses and redactions with no label", lines=14)
        button.click(
            run,
            inputs=[rows, key],
            outputs=[counts, scores, examples],
            concurrency_limit=1,
            api_visibility="private",  # not listed or callable as a public API endpoint
        )
    return demo


if __name__ == "__main__":
    build_ui().launch(show_error=False)
