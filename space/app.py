"""Hugging Face Space: clean a pinned dataset sample with Opami Protect and score it.

The same flow as the notebook. The key comes from the OPAMI_API_KEY secret in
the Space settings; it is never in this repo. Each row is one paid API call,
so one click cleans at most MAX_ROWS rows.
"""

from __future__ import annotations

import os

from opami_recipe import DATASET, REVISION, clean, format_counts, format_examples, format_scores, load_sample, score

MAX_ROWS = 50

INTRO = f"""\
# Clean a Hugging Face dataset with Opami Protect

Loads the first rows of [`{DATASET}`](https://huggingface.co/datasets/{DATASET}) \
(Apache-2.0, synthetic, commit `{REVISION[:7]}`), runs `Dataset.map()` with \
`client.protect(...)` on the text column, and checks the result against the dataset's PII labels.

**Precision** is the share of redacted spans that overlap a labelled PII span. **Recall** is the \
share of labelled spans fully redacted. The labels are incomplete, so precision is a lower bound.

**Placeholders are pseudonymisation, not anonymity.** Anything missed stays in the text, and the \
rest of the text can still identify a person."""


def run(n_rows: float) -> tuple[str, str, str]:
    """Clean the first `n_rows` rows; return counts, scores and examples."""
    if not os.environ.get("OPAMI_API_KEY"):
        return ("Set the OPAMI_API_KEY secret in the Space settings.", "", "")
    from opami_protect import OpamiProtect

    n = max(1, min(int(n_rows), MAX_ROWS))
    ds = load_sample(n)
    with OpamiProtect() as client:
        cleaned = clean(ds, client)
    report = score(ds, cleaned)
    return format_counts(report), format_scores(report), format_examples(report, cleaned)


def build_ui():  # type: ignore[no-untyped-def]
    import gradio as gr

    with gr.Blocks(title="Clean a dataset with Opami Protect") as demo:
        gr.Markdown(INTRO)
        rows = gr.Slider(1, MAX_ROWS, value=20, step=1, label="Rows from the pinned sample")
        button = gr.Button("Clean and score", variant="primary")
        counts = gr.Textbox(label="Before/after counts", lines=20)
        scores = gr.Textbox(label="Precision and recall", lines=4)
        examples = gr.Textbox(label="Misses and redactions with no label", lines=14)
        button.click(run, inputs=rows, outputs=[counts, scores, examples], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    build_ui().launch()
