"""The recipe end to end against the mock API and the local fixture: no key, no network."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from typing import Any

import datasets
import pytest
from conftest import ROOT, fixture_rows
from opami_protect import OpamiProtect

import opami_recipe as recipe

EXPECTED_COUNTS = """\
Rows: 3 before, 3 after
Labelled PII spans in the text: 5 before, 2 after (1 missed, 1 partly redacted)
Spans found by Opami Protect: 5

Spans found per type (Opami type, count):
  person.name.full      2
  banking.IBAN          1
  banking.invoice       1
  contact.phone         1

Labelled spans per type (dataset label, before, left after):
  name              2      0
  date              1      1
  iban              1      0
  phone_number      1      1"""

EXPECTED_SCORES = """\
Precision: 80.0% (4 of 5 redacted spans overlap a labelled PII span)
  with exact boundaries: 60.0% (3 of 5)
Recall: 60.0% (3 of 5 labelled spans fully redacted)
  at least partly redacted: 80.0%"""


def test_map_cleans_the_text_column(api: Any) -> None:
    ds = datasets.Dataset.from_list(fixture_rows())
    with OpamiProtect() as client:
        cleaned = recipe.clean(ds, client)

    assert api.texts == ds[recipe.TEXT_COLUMN]  # one protect call per row, the original text
    assert all(api.authorized)
    assert cleaned[0]["protected_text"] == "Payment from [PERSON_1], account [IBAN_1], on 2024-03-01."
    assert cleaned[1]["protected_text"] == "Call [PERSON_1] on [PHONE_1] 0958 about invoice [INVOICE_1]."
    assert cleaned[2]["protected_text"] == "No private details here."
    assert json.loads(cleaned[0]["opami_spans"]) == [
        {"start": 13, "end": 22, "type": "person.name.full"},
        {"start": 32, "end": 54, "type": "banking.IBAN"},
    ]
    # Neither the placeholder map nor the detected text is kept.
    assert set(cleaned.column_names) == set(ds.column_names) | {"protected_text", "opami_spans"}
    assert "Ana Silva" not in cleaned[0]["opami_spans"]


def test_before_after_counts_and_scores(api: Any) -> None:
    ds = datasets.Dataset.from_list(fixture_rows())
    with OpamiProtect() as client:
        cleaned = recipe.clean(ds, client)
    report = recipe.score(ds, cleaned)

    assert recipe.format_counts(report) == EXPECTED_COUNTS
    assert recipe.format_scores(report) == EXPECTED_SCORES
    examples = recipe.format_examples(report, cleaned)
    assert "Missed or partly redacted labelled spans (first 5 of 2):" in examples
    assert "row 0 date: ...nt GB29NWBK60161331926819, on [[2024-03-01]]...." in examples
    assert "row 1 phone_number: ...Call Bruno Costa on [[+44 20 7946 0958]] about invoice INV-2041...." in examples
    assert "row 1 banking.invoice: ...44 20 7946 0958 about invoice [[INV-2041]]...." in examples


def test_load_sample_pins_the_dataset(fake_hub: list[dict[str, Any]]) -> None:
    ds = recipe.load_sample(2)
    assert len(ds) == 2
    assert fake_hub == [
        {
            "path": "gretelai/synthetic_pii_finance_multilingual",
            "revision": "7b844d16738527a04264f50214cb426a4cea0897",
            "data_files": {"test": "data/English_test-00000-of-00001.parquet"},
            "split": "test",
        }
    ]
    assert 200 <= recipe.N_ROWS <= 500


def run_notebook(scope: dict[str, Any]) -> None:
    """Run the code cells in order in one namespace, as Jupyter does (one compile per cell)."""
    nb = json.loads((ROOT / "notebook" / "clean_dataset_with_opami_protect.ipynb").read_text(encoding="utf-8"))
    for i, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        # Shell and pip lines (%pip, !pip) are notebook magics, not Python.
        lines = [line for line in "".join(cell["source"]).splitlines() if not line.lstrip().startswith(("%", "!"))]
        exec(compile("\n".join(lines), f"<cell {i}>", "exec"), scope)


def test_notebook_runs_top_to_bottom(api: Any, fake_hub: list[dict[str, Any]]) -> None:
    out = io.StringIO()
    scope: dict[str, Any] = {"__name__": "__notebook__"}
    with contextlib.redirect_stdout(out):
        run_notebook(scope)

    printed = out.getvalue()
    assert "Loaded 3 rows of gretelai/synthetic_pii_finance_multilingual at 7b844d1" in printed
    assert EXPECTED_COUNTS in printed
    assert EXPECTED_SCORES in printed
    assert len(api.texts) == 3
    public = scope["public"]
    assert public.column_names == ["document_type", "language", "pii_types", "generated_text"]
    assert public[0]["generated_text"] == "Payment from [PERSON_1], account [IBAN_1], on 2024-03-01."


def test_notebook_stops_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPAMI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Set OPAMI_API_KEY first"):
        run_notebook({"__name__": "__notebook__"})


def load_space_app() -> Any:
    spec = importlib.util.spec_from_file_location("space_app", ROOT / "space" / "app.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_space_runs_the_same_flow(api: Any, fake_hub: list[dict[str, Any]]) -> None:
    app = load_space_app()
    counts, scores, examples = app.run(3)
    assert counts == EXPECTED_COUNTS
    assert scores == EXPECTED_SCORES
    assert "Redacted spans with no label (first 5 of 1)" in examples


def test_space_caps_rows_and_needs_a_key(
    api: Any, fake_hub: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    app = load_space_app()
    calls: list[int] = []
    monkeypatch.setattr(app, "load_sample", lambda n: calls.append(n) or datasets.Dataset.from_list(fixture_rows()))
    app.run(10_000)
    assert calls == [app.MAX_ROWS]
    monkeypatch.delenv("OPAMI_API_KEY")
    assert app.run(3)[0] == "Set the OPAMI_API_KEY secret in the Space settings."


def test_notebook_and_space_are_built_from_the_source() -> None:
    spec = importlib.util.spec_from_file_location("build", ROOT / "scripts" / "build.py")
    assert spec and spec.loader
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    for path, text in build.outputs().items():
        assert path.read_text(encoding="utf-8") == text, f"{path.name} is out of date: run python scripts/build.py"


def test_no_key_in_the_repo() -> None:
    prefix = "opk" + "_"  # Opami keys start with this
    skip = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__"}
    for path in ROOT.rglob("*"):
        parts = set(path.relative_to(ROOT).parts)
        if path.is_file() and not skip & parts and path.suffix in {".py", ".ipynb", ".md", ".txt", ".toml", ".yml"}:
            text = path.read_text(encoding="utf-8").replace(prefix + "...", "")
            assert prefix not in text, path
