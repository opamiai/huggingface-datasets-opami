# huggingface-datasets-opami

A recipe: clean a Hugging Face dataset with `datasets.Dataset.map()` and [Opami Protect](https://console.opami.ai/docs), then check the result against the dataset's own PII labels. It comes as a notebook (runs on Kaggle, Colab or your machine) and as a small Gradio Space with the same flow.

**Placeholders are pseudonymisation, not anonymity.** Anything the model misses stays in the text, and the rest of the text can still identify a person.

## What it does

1. Loads a small, pinned sample of a public dataset that already has labelled PII spans.
2. Runs `Dataset.map()` with `client.protect(...)` on the text column: one API call per row. Each row gets `protected_text` (the text with placeholders such as `[PERSON_1]`) and `opami_spans` (offsets and types of what was found).
3. Prints before/after counts: rows, spans found per type, and labelled spans left in the text.
4. Prints precision and recall against the labels, and the misses and false positives of the run, in context.
5. Keeps only the cleaned text. The placeholder map, which holds the real details, is never stored, so the cleaned dataset has no way back to them.

## Dataset

[`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual), Apache-2.0: synthetic financial documents with labelled PII spans (`pii_spans`, 29 labels). The recipe pins commit `7b844d16738527a04264f50214cb426a4cea0897` and takes the first 200 rows of `data/English_test-00000-of-00001.parquet`: 274,916 characters with 903 labelled spans. Because every row is a paid API call, the sample is small so a rerun is cheap. Change `N_ROWS` in `opami_recipe.py` to run more.

## How it is measured

- **Precision:** the share of redacted spans that match a labelled PII span. A span matches if it overlaps a labelled span by at least one character, whatever the type. Precision with exact boundaries is printed next to it.
- **Recall:** the share of labelled spans whose every non-space character was redacted. The share redacted at least in part is printed next to it.
- **Spans left in the text:** labelled spans that were missed or only partly redacted. Their text is still readable in `protected_text`.

## Run the notebook

Needs Python 3.10+, an Opami Protect API key and the dataset download (about 3 MB).

- **Kaggle or Colab:** upload `notebook/clean_dataset_with_opami_protect.ipynb`, add `OPAMI_API_KEY` as a secret, and uncomment the two lines for your platform in the key cell. Then run all cells.
- **Your machine:**

  ```sh
  python3 -m venv .venv && . .venv/bin/activate
  pip install -r requirements.txt jupyter
  export OPAMI_API_KEY="opk_..."   # create a key at https://console.opami.ai
  jupyter notebook notebook/clean_dataset_with_opami_protect.ipynb
  ```

The key is read from the environment only. It is not in this repo, the notebook or the Space.

## Run the Space locally

`space/` is a Hugging Face Space (Gradio). It runs the same flow on up to 50 rows per click.

```sh
cd space
pip install -r requirements.txt gradio==6.33.0
OPAMI_API_KEY="opk_..." python app.py
```

On Hugging Face, set `OPAMI_API_KEY` as a Space secret. Every click spends credit on that key, so keep the Space private or ask people to duplicate it with their own key.

## Honest limits

The notebook prints the misses and false positives of each run; read them before trusting the numbers. What the data shows:

- **The labels are incomplete, so precision is a lower bound.** The dataset does not label every private detail. In row 0, for example, the person name `SCARPETTA,COSTANZO` and the street address are not labelled; only the employee ID is. A correct redaction of an unlabelled detail counts against precision here.
- **The type lists differ.** Opami Protect has 159 types (such as `financial.amount`, `banking.invoice` or `person.role`); the dataset has 29 labels. Matching ignores the type.
- **Overlap is lenient.** A redaction that covers part of a labelled span counts for precision; the exact-boundary figure shows how often the boundaries agree.
- **Misses stay in the text.** Every labelled span listed as missed or partly redacted is still readable in `protected_text`.
- **One sample, one domain.** 200 synthetic English financial documents. Other languages, domains and real data will score differently.

## Develop

`opami_recipe.py` is the one source of the helper code. `python scripts/build.py` writes it into the notebook and copies it to `space/`; `python scripts/build.py --check` fails if they are out of date.

The tests use a local mock of `POST /v1/detect` and a three-row fixture in the dataset's format (`tests/fixtures/sample.jsonl`). They need no key and no network (connections other than to this machine are refused). They check the `map()` output, the before/after counts, the precision and recall maths on hand-made spans, that the notebook runs top to bottom, and the Space's flow.

```sh
uv sync
uv run ruff check .
uv run python scripts/build.py --check
uv run pytest
```

## Licence

MIT. See [LICENSE](LICENSE). The dataset is Apache-2.0, by Gretel.
