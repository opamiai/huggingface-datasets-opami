"""Write the notebook and the Space's copy of opami_recipe.py from the one source.

Usage:
  python scripts/build.py          write notebook/ and space/opami_recipe.py
  python scripts/build.py --check  exit 1 if either is out of date
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "opami_recipe.py"
NOTEBOOK = ROOT / "notebook" / "clean_dataset_with_opami_protect.ipynb"
SPACE_COPY = ROOT / "space" / "opami_recipe.py"

INSTALL = "%pip install -q datasets==5.2.0 opami-protect==0.1.0"

INTRO = """\
# Clean a Hugging Face dataset with Opami Protect

This notebook loads a small, pinned sample of a public dataset that already has PII labels, \
runs `Dataset.map()` with `client.protect(...)` from [Opami Protect](https://console.opami.ai/docs) \
on the text column, and then checks the result against the labels: before/after counts, \
precision and recall, and the misses and false positives of this run.

- **Dataset:** [`gretelai/synthetic_pii_finance_multilingual`]\
(https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) (Apache-2.0), \
synthetic financial documents with labelled PII spans. Pinned to commit `7b844d1`; \
the first 200 rows of the English test file, about 275,000 characters.
- **Needs:** Python 3.10+, an Opami Protect API key in `OPAMI_API_KEY` (create one at \
<https://console.opami.ai>), and the dataset download. Each row is one paid API call of at most 20,000 characters; \
the API keeps neither the text nor what it found.

**Placeholders are pseudonymisation, not anonymity.** Anything the model misses stays in the \
text, and the rest of the text can still identify a person."""

KEY = """\
import os

# Colab: add OPAMI_API_KEY under Secrets (the key icon), then uncomment:
# from google.colab import userdata; os.environ["OPAMI_API_KEY"] = userdata.get("OPAMI_API_KEY")
# Kaggle: add OPAMI_API_KEY under Add-ons > Secrets, then uncomment:
# from kaggle_secrets import UserSecretsClient
# os.environ["OPAMI_API_KEY"] = UserSecretsClient().get_secret("OPAMI_API_KEY")
if not os.environ.get("OPAMI_API_KEY"):
    raise RuntimeError("Set OPAMI_API_KEY first: create a key at https://console.opami.ai")"""

LIMITS = """\
## Honest limits

Read the examples printed above before you trust the numbers. Our own run (3 December 2026, \
`opami-protect` 0.1.0, the same 200 rows) gave precision 24.1% (15.9% with exact boundaries) \
and recall 86.0% (96.9% at least partly redacted). What that run and the data show:

- **Addresses and phone numbers are the weak spot.** Of 152 labelled street addresses, 75 were \
missed or only partly redacted; of 31 phone numbers, 14. Most of what is left (98 of 126 spans overall) is partial: \
Opami Protect often splits an address into postcode, city and region, and any part not covered stays \
readable. Names (13 of 278 left) and companies (17 of 214) did better, and every labelled card \
number, IBAN, SSN, password and API key was fully redacted.
- **It redacts far more than the labels mark, so precision is low.** 3,295 of the 4,344 redacted \
spans overlap no label. Part of that is real private data the labels leave out: in row 0 the \
name `SCARPETTA,COSTANZO` and the address are not labelled, only the employee ID. Part is \
detail the dataset never labels, such as amounts (559 spans), dates and cities. And part is \
over-redaction: 1,161 spans came back typed `unknown`, among them the field tags of the SWIFT message in row 0 \
(`:20:MT799`, `:25:041122`), which turns that message into mostly placeholders.
- **Types can be wrong even when the text is covered.** In row 0 the address \
`441 JULIE SQUARES, SOUTH KAREN` came back as a postcode and two cities, and `SCARPETTA,COSTANZO` came back as two \
separate names. Matching here ignores the type, so this does not lower the scores.
- **Overlap is lenient.** A redaction that covers part of a labelled span counts for precision. \
Exact-boundary precision is printed next to it, and recall counts only labelled spans whose \
every non-space character was redacted.
- **Misses stay in the text.** Every labelled span listed under "missed or partly redacted" is \
still readable, fully or in part, in `protected_text`.
- **One sample, one domain.** 200 synthetic English financial documents. Other languages, \
domains, real data and later model versions will score differently; rerun to check yours.
- **Rows.** Each row is one call of at most 20,000 characters. A longer row raises \
`TextTooLongError` and stops `Dataset.map()`; rows before it are already billed. For longer \
documents use nemo-curator-opami, which splits them. Empty, whitespace-only and missing (`None`) \
rows are returned unchanged with no call and no charge.
- **Placeholders are pseudonymisation, not anonymity.** Anything missed stays in the text, \
and the rest of the text can still identify a person."""

KEEP = """\
## Keep only the cleaned text

Drop the original text, the labels (their offsets point into the original text) and the \
redaction offsets. The placeholder map with the real details was never kept, so the cleaned \
dataset has no way back to them."""

KEEP_CODE = """\
public = cleaned.remove_columns([TEXT_COLUMN, LABEL_COLUMN, "opami_spans"])
public = public.rename_column("protected_text", TEXT_COLUMN)
print(public)
# public.save_to_disk("cleaned")  # or public.push_to_hub(...) once you have checked it"""


def cells() -> list[tuple[str, str]]:
    source = SOURCE.read_text(encoding="utf-8").rstrip("\n")
    return [
        ("markdown", INTRO),
        ("code", INSTALL),
        ("code", KEY),
        (
            "markdown",
            "## Helper code\n\nLoading, cleaning and scoring. The same file is `opami_recipe.py` in the repo.",
        ),
        ("code", source),
        ("markdown", "## 1. Load the pinned sample"),
        ("code", 'ds = load_sample()\nprint(f"Loaded {len(ds)} rows of {DATASET} at {REVISION[:7]}")'),
        (
            "markdown",
            "## 2. Clean the text column with `Dataset.map()`\n\n"
            "One `client.protect(...)` call per row. It adds `protected_text` and `opami_spans` "
            "(offsets and types of what was found).",
        ),
        (
            "code",
            "from opami_protect import OpamiProtect\n\n"
            "client = OpamiProtect()  # reads OPAMI_API_KEY\n"
            "cleaned = clean(ds, client)\n"
            'print(cleaned[0]["protected_text"][:400])',
        ),
        ("markdown", "## 3. Before/after counts"),
        ("code", "report = score(ds, cleaned)\nprint(format_counts(report))"),
        (
            "markdown",
            "## 4. Precision and recall against the labels\n\n"
            "**Precision** is the share of redacted spans that match a labelled PII span (any "
            "character overlap, any type). **Recall** is the share of labelled spans fully redacted.",
        ),
        ("code", "print(format_scores(report))"),
        ("markdown", "## 5. Misses and false positives from this run"),
        ("code", "print(format_examples(report, cleaned, k=10))"),
        ("markdown", LIMITS),
        ("markdown", KEEP),
        ("code", KEEP_CODE),
    ]


def render_notebook() -> str:
    nb_cells = []
    for i, (kind, text) in enumerate(cells()):
        cell: dict[str, object] = {
            "cell_type": kind,
            "id": f"cell-{i:02d}",
            "metadata": {},
            "source": text.splitlines(keepends=True),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        nb_cells.append(cell)
    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def outputs() -> dict[Path, str]:
    return {NOTEBOOK: render_notebook(), SPACE_COPY: SOURCE.read_text(encoding="utf-8")}


def main(argv: list[str]) -> int:
    stale = [p for p, text in outputs().items() if not p.exists() or p.read_text(encoding="utf-8") != text]
    if "--check" in argv:
        for p in stale:
            print(f"out of date: {p.relative_to(ROOT)} (run python scripts/build.py)")
        return 1 if stale else 0
    for p, text in outputs().items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
