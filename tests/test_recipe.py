"""The recipe end to end against the mock API and the local fixture: no key, no network."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from typing import Any

import datasets
import opami_protect
import pytest
from conftest import EXPECTED_COUNTS, EXPECTED_SCORES, ROOT, fixture_rows
from opami_protect import OpamiProtect

import opami_recipe as recipe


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
    scope: dict[str, Any] = {"__name__": "__main__"}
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
        run_notebook({"__name__": "__main__"})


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


@pytest.mark.parametrize("blank", ["", "   \n\t", None])
def test_protect_row_skips_blank_rows(api: Any, blank: Any) -> None:
    with OpamiProtect() as client:
        out = recipe.protect_row({recipe.TEXT_COLUMN: blank}, client)
        assert out == {"protected_text": blank, "opami_spans": "[]"}
        assert api.texts == []
        out = recipe.protect_row({recipe.TEXT_COLUMN: "Call Ana Silva."}, client)
    assert out["protected_text"] == "Call [PERSON_1]."
    assert api.texts == ["Call Ana Silva."]


def test_clean_with_blank_rows(api: Any) -> None:
    texts = ["Call Ana Silva.", "", "   \n\t", None, "Pay GB29NWBK60161331926819 now."]
    labels = ["[]"] * len(texts)
    features = datasets.Features(
        {recipe.TEXT_COLUMN: datasets.Value("string"), recipe.LABEL_COLUMN: datasets.Value("string")}
    )
    ds = datasets.Dataset.from_dict({recipe.TEXT_COLUMN: texts, recipe.LABEL_COLUMN: labels}, features=features)
    with OpamiProtect() as client:
        cleaned = recipe.clean(ds, client)

    assert api.texts == ["Call Ana Silva.", "Pay GB29NWBK60161331926819 now."]
    assert cleaned["protected_text"] == ["Call [PERSON_1].", "", "   \n\t", None, "Pay [IBAN_1] now."]
    assert cleaned["opami_spans"][1:4] == ["[]", "[]", "[]"]
    report = recipe.score(ds, cleaned)
    assert report.rows_after == 5
    recipe.format_examples(report, cleaned)


def test_row_limit_is_20000_characters(api: Any) -> None:
    with OpamiProtect() as client:
        with pytest.raises(opami_protect.TextTooLongError):
            recipe.protect_row({recipe.TEXT_COLUMN: "a" * 20001}, client)
        out = recipe.protect_row({recipe.TEXT_COLUMN: "a" * 20000}, client)
    assert out["protected_text"] == "a" * 20000
    assert [len(t) for t in api.texts] == [20001, 20000]


def test_limits_are_stated_without_a_link() -> None:
    nb = json.loads((ROOT / "notebook" / "clean_dataset_with_opami_protect.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
    limits = next(c for c in cells if c.startswith("## Honest limits"))
    for text in ((ROOT / "README.md").read_text(encoding="utf-8"), limits):
        assert "20,000" in text
        assert "nemo-curator-opami" in text
        line = next(ln for ln in text.splitlines() if "nemo-curator-opami" in ln)
        assert "](" not in line and "http" not in line
        assert "github.com/opamiai/nemo-curator-opami" not in text
        assert "[nemo-curator-opami]" not in text
