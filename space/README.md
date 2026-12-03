---
title: Clean a dataset with Opami Protect
emoji: 🔒
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
license: mit
---

# Clean a dataset with Opami Protect

The same flow as the notebook in this recipe: load a pinned sample of
[`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual),
run `Dataset.map()` with `client.protect(...)` on the text column, and print before/after counts,
precision, recall and examples of misses and false positives.

Each visitor pastes their own Opami Protect key (create one at https://console.opami.ai). The key
is used for that click only and is not stored or logged. The Space owner sets no `OPAMI_API_KEY`
secret. Every row is one paid call on the visitor's key, at most 50 rows per click.

The other option is to publish the Space as private only, with an owner key. This Space does not
do that: it uses the visitor's own key.

Placeholders are pseudonymisation, not anonymity.

Run it locally: `pip install -r requirements.txt gradio==6.33.0 && python app.py`, then paste your key in the page.
