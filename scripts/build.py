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
<https://console.opami.ai>), and the dataset download. Each row is one paid API call; \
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

Read the examples printed above before you trust the numbers. What they and the data show:

- **The labels are incomplete, so precision is a lower bound.** The dataset does not label every \
private detail. In row 0, for example, the person name `SCARPETTA,COSTANZO` and the street address \
are not labelled; only the employee ID is. A correct redaction of an unlabelled detail counts \
against precision here. The list of "redacted spans with no label" shows how many of the \
false positives are real private details the labels left out.
- **The type lists differ.** Opami Protect has 159 types (for example `financial.amount`, \
`banking.invoice`, `person.role`); the dataset has 29 labels. Matching ignores the type: a \
redacted span counts as correct if it overlaps any labelled span.
- **Overlap is lenient.** A redaction that covers part of a labelled span counts for precision. \
Precision with exact boundaries is printed next to it, and recall counts only labelled spans \
whose every non-space character was redacted.
- **Misses stay in the text.** Every labelled span listed under "missed or partly redacted" is \
still readable, fully or in part, in `protected_text`.
- **One sample, one domain.** 200 synthetic English financial documents. Other languages, \
domains and real data will score differently.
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
