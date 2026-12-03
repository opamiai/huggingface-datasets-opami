"""The precision, recall and coverage maths on hand-made spans."""

from __future__ import annotations

import pytest

from opami_recipe import Report, coverage, format_scores, score_row

TEXT = "abcde fghij klmno pqrst uvwxy z0123 45678 9"


def test_precision_and_recall_on_known_spans() -> None:
    gold = [(0, 5, "name"), (6, 11, "iban"), (12, 17, "date")]
    found = [
        (0, 5, "person.name.full"),  # exact match
        (7, 10, "banking.IBAN"),  # inside a labelled span: matches, partly covers it
        (24, 29, "financial.amount"),  # no label
        (30, 35, "banking.invoice"),  # no label
    ]
    report = Report()
    score_row(report, 0, TEXT, gold, found)

    assert report.found == 4
    assert report.found_matching == 2
    assert report.precision == pytest.approx(0.5)
    assert report.found_exact == 1
    assert report.precision_exact == pytest.approx(0.25)
    assert (report.covered, report.partly, report.missed) == (1, 1, 1)
    assert report.recall == pytest.approx(1 / 3)
    assert report.recall_any == pytest.approx(2 / 3)
    assert report.left == 2
    assert report.left_per_type == {"iban": 1, "date": 1}
    assert [s for _, s in report.extras] == [(24, 29, "financial.amount"), (30, 35, "banking.invoice")]
    assert [s for _, s in report.misses] == [(6, 11, "iban"), (12, 17, "date")]
    assert "Precision: 50.0% (2 of 4 redacted spans overlap a labelled PII span)" in format_scores(report)


def test_touching_spans_do_not_overlap() -> None:
    report = Report()
    score_row(report, 0, TEXT, [(0, 5, "name")], [(5, 6, "x")])
    assert report.found_matching == 0
    assert report.missed == 1


def test_coverage_ignores_spaces_and_joins_spans() -> None:
    text = "Ana Silva rest"
    gold = (0, 10, "name")  # includes the trailing space
    assert coverage(text, gold, [(0, 9, "person.name.full")]) == "covered"
    assert coverage(text, gold, [(0, 3, "a"), (4, 9, "b")]) == "covered"
    assert coverage(text, gold, [(0, 3, "a")]) == "partly"
    assert coverage(text, gold, [(11, 14, "a")]) == "missed"


def test_empty_report_scores_zero() -> None:
    report = Report()
    assert (report.precision, report.recall, report.precision_exact, report.recall_any) == (0, 0, 0, 0)
