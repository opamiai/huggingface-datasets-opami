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

The notebook reads the key from the environment only. The Space asks for a pasted key. Neither is in this repo.

## Run the Space locally

`space/` is a Hugging Face Space (Gradio). It runs the same flow on up to 50 rows per click.

```sh
cd space
pip install -r requirements.txt gradio==6.33.0
python app.py
```

Then paste your key in the page. Each visitor pastes their own Opami Protect key (create one at https://console.opami.ai); the key is used for that click only and is not stored or logged. The Space owner sets no `OPAMI_API_KEY` secret, and every row is one paid call on the visitor's key, at most 50 rows per click. The other option is to publish the Space as private only, with an owner key; this Space does not do that, it uses the visitor's own key.

## Honest limits

From our own run of the notebook on 3 December 2026 (`opami-protect` 0.1.0, the same 200 rows, 4,344 spans redacted):

| | Result |
|---|---|
| Precision (overlaps a label) | 24.1% (1,049 of 4,344) |
| Precision, exact boundaries | 15.9% (690 of 4,344) |
| Recall (fully redacted) | 86.0% (777 of 903) |
| Recall, at least partly redacted | 96.9% |
| Labelled spans left in the text | 126 (28 missed, 98 partly redacted) |

The notebook prints the misses and false positives of each run; read them before trusting the numbers. What this run and the data show:

- **Addresses and phone numbers are the weak spot.** Of 152 labelled street addresses, 75 were missed or only partly redacted (for example `8370 Thomas Mall, 19852, Kelseymouth` in row 2 and `123 Main Street, New York, NY 10001, USA` in row 9); of 31 phone numbers, 14. Most of what is left (98 of 126 spans overall) is partial: Opami Protect often splits an address into postcode, city and region, and any part not covered stays readable. Names (13 of 278 left) and companies (17 of 214) did better, and every labelled card number, IBAN, SSN, password and API key was fully redacted.
- **It redacts far more than the labels mark, so precision is low.** 3,295 of the 4,344 redacted spans overlap no label. Part of that is real private data the labels leave out: in row 0 the name `SCARPETTA,COSTANZO` and the address are not labelled, only the employee ID. Part is detail the dataset never labels, such as amounts (559 spans), dates and cities. And part is over-redaction: 1,161 spans came back typed `unknown`, among them the field tags of the SWIFT message in row 0 (`:20:MT799`, `:25:041122`), which turns that message into mostly placeholders.
- **Types can be wrong even when the text is covered.** In row 0 the address `441 JULIE SQUARES, SOUTH KAREN` came back as a postcode and two cities, and `SCARPETTA,COSTANZO` came back as two separate names. Matching ignores the type, so this does not lower the scores.
- **Overlap is lenient.** A redaction that covers part of a labelled span counts for precision; the exact-boundary figure shows how often the boundaries agree.
- **Misses stay in the text.** Every labelled span listed as missed or partly redacted is still readable in `protected_text`.
- **One sample, one domain.** 200 synthetic English financial documents. Other languages, domains, real data and later model versions will score differently; rerun to check yours.
- **Rows.** Each row is one call of at most 20,000 characters. A longer row raises `TextTooLongError` and stops `Dataset.map()`; rows before it are already billed. For longer documents use nemo-curator-opami, which splits them. Empty, whitespace-only and missing (`None`) rows are returned unchanged with no call and no charge.
- **Placeholders are pseudonymisation, not anonymity.** Anything missed stays in the text, and the rest of the text can still identify a person.

## Develop

`opami_recipe.py` is the one source of the helper code. `python scripts/build.py` writes it into the notebook and copies it to `space/`; `python scripts/build.py --check` fails if they are out of date.

The tests use a local mock of `POST /v1/detect` and a three-row fixture in the dataset's format (`tests/fixtures/sample.jsonl`). They need no key and no network (connections other than to this machine are refused). They check the `map()` output, the before/after counts, the precision and recall maths on hand-made spans, that the notebook runs top to bottom, and the Space's flow. The Space tests also prove that it makes no call without a pasted key (even with `OPAMI_API_KEY` set), sends the pasted key and no other, and shows the key in no output, log line or error message, also when the dataset load, the cleaning or the scoring fails with an error that is not from the SDK.

```sh
uv sync
uv run ruff check .
uv run python scripts/build.py --check
uv run pytest
```

## Licence

MIT. See [LICENSE](LICENSE). The dataset is Apache-2.0, by Gretel.
