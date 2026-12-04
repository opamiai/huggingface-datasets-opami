"""Clean a Hugging Face dataset with Opami Protect, then score it against the labels.

This file is the one source of the recipe's helper code. The notebook embeds it
in a cell and the Space imports a copy of it; `python scripts/build.py` writes
both, and the tests check they are in sync.

Placeholders are pseudonymisation, not anonymity: anything the model misses
stays in the text, and the rest of the text can still identify a person.
"""

import json
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# The dataset: synthetic financial documents with labelled PII spans (Apache-2.0).
DATASET = "gretelai/synthetic_pii_finance_multilingual"
REVISION = "7b844d16738527a04264f50214cb426a4cea0897"  # pinned commit
DATA_FILE = "data/English_test-00000-of-00001.parquet"  # English rows of the test split
N_ROWS = 200  # the first 200 rows: about 275,000 characters, so a rerun is cheap
TEXT_COLUMN = "generated_text"
LABEL_COLUMN = "pii_spans"  # JSON string: [{"start": 0, "end": 8, "label": "name"}, ...]


def load_sample(n_rows: int = N_ROWS) -> Any:
    """Load the pinned sample: the first `n_rows` English test rows."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, revision=REVISION, data_files={"test": DATA_FILE}, split="test")
    return ds.select(range(min(n_rows, len(ds))))


def protect_row(row: dict[str, Any], client: Any) -> dict[str, Any]:
    """One `client.protect(...)` call per row, for `Dataset.map()`.

    Adds `protected_text` (the text with placeholders) and `opami_spans` (JSON
    offsets and types of what was found, in the original text). The placeholder
    map holds the real details, so it is not kept: the cleaned dataset has no
    way back to them. The detected text is not kept either.

    Blank or missing text (`None`, empty or whitespace-only) is returned
    unchanged with no call. Text over 20,000 characters raises
    `TextTooLongError`, which stops `Dataset.map()`.
    """
    text = row[TEXT_COLUMN]
    if text is None or (isinstance(text, str) and not text.strip()):
        return {"protected_text": text, "opami_spans": "[]"}
    result = client.protect(text)
    spans = [{"start": d.start, "end": d.end, "type": d.type} for d in result.detections]
    return {"protected_text": result.text, "opami_spans": json.dumps(spans)}


def clean(ds: Any, client: Any) -> Any:
    """Run `Dataset.map()` with `client.protect(...)` on the text column."""
    return ds.map(
        protect_row,
        fn_kwargs={"client": client},
        # A fresh fingerprint: the client cannot be hashed, and an old cached
        # result must never stand in for this run.
        new_fingerprint=f"opami-protect-{uuid.uuid4().hex}",
        load_from_cache_file=False,
        desc="Opami Protect",
    )


# ---------------------------------------------------------------------------
# Scoring. A span is (start, end, kind) with end exclusive, in code points.
# ---------------------------------------------------------------------------

Span = tuple[int, int, str]


def labelled_spans(row: dict[str, Any]) -> list[Span]:
    """The dataset's labelled PII spans of one row."""
    return [(s["start"], s["end"], s["label"]) for s in json.loads(row[LABEL_COLUMN])]


def found_spans(row: dict[str, Any]) -> list[Span]:
    """What Opami Protect found in one row (after `clean`)."""
    return [(s["start"], s["end"], s["type"]) for s in json.loads(row["opami_spans"])]


def overlaps(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def coverage(text: str, gold: Span, found: list[Span]) -> str:
    """'covered', 'partly' or 'missed': how much of a labelled span was redacted.

    Only non-space characters count, so a redaction that stops before a
    trailing space still covers the span.
    """
    chars = [i for i in range(gold[0], gold[1]) if not text[i].isspace()]
    hit = sum(1 for i in chars if any(f[0] <= i < f[1] for f in found))
    if chars and hit == len(chars):
        return "covered"
    return "partly" if hit else "missed"


@dataclass
class Report:
    rows_before: int = 0
    rows_after: int = 0
    labelled: int = 0  # labelled spans in the original text
    covered: int = 0
    partly: int = 0
    missed: int = 0
    found: int = 0  # spans Opami Protect redacted
    found_matching: int = 0  # ... that overlap a labelled span
    found_exact: int = 0  # ... with the same start and end as a labelled span
    found_per_type: Counter[str] = field(default_factory=Counter)
    labelled_per_type: Counter[str] = field(default_factory=Counter)
    left_per_type: Counter[str] = field(default_factory=Counter)  # partly or missed
    misses: list[tuple[int, Span]] = field(default_factory=list)  # (row, labelled span)
    extras: list[tuple[int, Span]] = field(default_factory=list)  # (row, found span)

    @property
    def left(self) -> int:
        """Labelled spans still (fully or partly) in the text after cleaning."""
        return self.partly + self.missed

    @property
    def precision(self) -> float:
        """Share of redacted spans that overlap a labelled PII span."""
        return self.found_matching / self.found if self.found else 0.0

    @property
    def precision_exact(self) -> float:
        """Share of redacted spans with exactly the boundaries of a labelled span."""
        return self.found_exact / self.found if self.found else 0.0

    @property
    def recall(self) -> float:
        """Share of labelled PII spans fully redacted."""
        return self.covered / self.labelled if self.labelled else 0.0

    @property
    def recall_any(self) -> float:
        """Share of labelled PII spans at least partly redacted."""
        return (self.covered + self.partly) / self.labelled if self.labelled else 0.0


def score_row(report: Report, index: int, text: str, gold: list[Span], found: list[Span]) -> None:
    """Add one row's spans to `report`."""
    report.labelled += len(gold)
    report.found += len(found)
    for g in gold:
        report.labelled_per_type[g[2]] += 1
        state = coverage(text, g, found)
        setattr(report, state, getattr(report, state) + 1)
        if state != "covered":
            report.left_per_type[g[2]] += 1
            report.misses.append((index, g))
    for f in found:
        report.found_per_type[f[2]] += 1
        if any(overlaps(f, g) for g in gold):
            report.found_matching += 1
        else:
            report.extras.append((index, f))
        if any(f[0] == g[0] and f[1] == g[1] for g in gold):
            report.found_exact += 1


def score(before: Any, after: Any) -> Report:
    """Compare the cleaned dataset with the labels of the original."""
    report = Report(rows_before=len(before), rows_after=len(after))
    for i, row in enumerate(after):
        score_row(report, i, row[TEXT_COLUMN], labelled_spans(row), found_spans(row))
    return report


def _table(counts: Counter[str], other: Counter[str] | None = None) -> str:
    width = max((len(k) for k in counts), default=0)
    lines = []
    for kind, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        extra = f"  {other[kind]:>5}" if other is not None else ""
        lines.append(f"  {kind:<{width}}  {n:>5}{extra}")
    return "\n".join(lines)


def format_counts(report: Report) -> str:
    """Before/after counts: rows, spans found per type, spans left in the text."""
    return "\n".join(
        [
            f"Rows: {report.rows_before} before, {report.rows_after} after",
            f"Labelled PII spans in the text: {report.labelled} before, "
            f"{report.left} after ({report.missed} missed, {report.partly} partly redacted)",
            f"Spans found by Opami Protect: {report.found}",
            "",
            "Spans found per type (Opami type, count):",
            _table(report.found_per_type),
            "",
            "Labelled spans per type (dataset label, before, left after):",
            _table(report.labelled_per_type, report.left_per_type),
        ]
    )


def format_scores(report: Report) -> str:
    """Precision and recall against the dataset's labels."""
    return "\n".join(
        [
            f"Precision: {report.precision:.1%} ({report.found_matching} of {report.found} "
            "redacted spans overlap a labelled PII span)",
            f"  with exact boundaries: {report.precision_exact:.1%} ({report.found_exact} of {report.found})",
            f"Recall: {report.recall:.1%} ({report.covered} of {report.labelled} labelled spans fully redacted)",
            f"  at least partly redacted: {report.recall_any:.1%}",
        ]
    )


def _context(text: str, span: Span, width: int = 30) -> str:
    start, end = span[0], span[1]
    before = text[max(0, start - width) : start]
    after = text[end : end + width]
    return " ".join(f"...{before}[[{text[start:end]}]]{after}...".split())


def format_examples(report: Report, dataset: Any, k: int = 5) -> str:
    """The first `k` misses and the first `k` redactions with no label, in context."""
    lines = [f"Missed or partly redacted labelled spans (first {k} of {len(report.misses)}):"]
    for i, span in report.misses[:k]:
        lines.append(f"  row {i} {span[2]}: {_context(dataset[i][TEXT_COLUMN], span)}")
    lines.append(f"Redacted spans with no label (first {k} of {len(report.extras)}):")
    for i, span in report.extras[:k]:
        lines.append(f"  row {i} {span[2]}: {_context(dataset[i][TEXT_COLUMN], span)}")
    return "\n".join(lines)
