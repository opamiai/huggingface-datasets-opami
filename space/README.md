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

Set `OPAMI_API_KEY` as a secret in the Space settings. Every row is one paid call on that key and
anyone who can open the Space can click the button, so keep the Space private or ask users to
duplicate it with their own key. One click cleans at most 50 rows.

Placeholders are pseudonymisation, not anonymity.

Run it locally: `pip install -r requirements.txt gradio==6.33.0 && OPAMI_API_KEY=opk_... python app.py`
