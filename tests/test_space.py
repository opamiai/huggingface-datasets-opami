"""The Space against the mock API: it only ever uses the key the visitor pastes, and never leaks it.

No real key and no network. Test keys are built from two parts so the repo scan in
test_recipe.py (test_no_key_in_the_repo) finds no key-shaped string.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from typing import Any

import datasets
import opami_protect
import pytest
from conftest import EXPECTED_COUNTS, EXPECTED_SCORES, ROOT, fixture_rows, load_space_app
from mock_api import MockAPI
from opami_protect import OpamiProtect, OpamiProtectError

KEY = "opk" + "_test_key"
ENV_KEY = "opk" + "_owner_key_from_env"


@pytest.fixture
def app() -> Any:
    return load_space_app()


@pytest.fixture
def loads(app: Any, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the Space's load_sample with the fixture rows; record each n asked for."""
    calls: list[int] = []

    def load_sample(n: int) -> datasets.Dataset:
        calls.append(n)
        return datasets.Dataset.from_list(fixture_rows())

    monkeypatch.setattr(app, "load_sample", load_sample)
    return calls


@pytest.fixture
def no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make the SDK's retry waits instant; record them."""
    waits: list[float] = []
    monkeypatch.setattr(OpamiProtect, "_sleep", lambda self, seconds: waits.append(seconds))
    return waits


@pytest.fixture
def failing_api(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[MockAPI]:
    """A mock API that answers every request with the status in request.param, an owner key in the env."""
    with MockAPI(status=request.param) as mock:
        monkeypatch.setenv("OPAMI_API_KEY", ENV_KEY)
        monkeypatch.setenv("OPAMI_BASE_URL", mock.base_url)
        yield mock


def assert_key_not_leaked(
    app: Any, outputs: tuple[str, str, str], capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> tuple[str, str]:
    for text in outputs:
        assert KEY not in text
    out, err = capsys.readouterr()
    assert KEY not in out
    assert KEY not in err
    assert KEY not in caplog.text
    for record in caplog.records:
        assert KEY not in record.getMessage()
        assert KEY not in repr(record.args)
        assert KEY not in (record.exc_text or "")
    assert not [name for name, value in os.environ.items() if KEY in value]
    assert not [name for name, value in vars(app).items() if isinstance(value, str) and KEY in value]
    return out, err


# 1 and 2: no key, no request, no dataset load, even with an owner key in the environment.
@pytest.mark.parametrize("pasted", ["", "   ", None])
def test_no_key_means_no_request(app: Any, api: MockAPI, loads: list[int], pasted: str | None) -> None:
    assert os.environ["OPAMI_API_KEY"]  # the api fixture sets one: it must not be used
    assert app.run(20, pasted) == (app.NEED_KEY, "", "")
    assert app.NEED_KEY == "Paste your Opami API key above. Get one at console.opami.ai."
    assert api.texts == []
    assert api.auth_headers == []
    assert loads == []


# 3 and 4: the pasted key wins over an environment key, and appears nowhere else.
def test_pasted_key_is_sent_and_not_leaked(
    app: Any,
    api: MockAPI,
    fake_hub: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("OPAMI_API_KEY", ENV_KEY)
    caplog.set_level(logging.DEBUG)

    outputs = app.run(5, f"  {KEY}  ")

    counts, scores, examples = outputs
    assert counts == EXPECTED_COUNTS
    assert scores == EXPECTED_SCORES
    assert "Redacted spans with no label (first 5 of 1)" in examples
    assert len(api.texts) == 3
    assert api.auth_headers == ["Bearer " + KEY] * 3
    assert_key_not_leaked(app, outputs, capsys, caplog)


# 4 and 5: an API error is shown by type and message, without the key, and run does not raise.
@pytest.mark.parametrize("failing_api", [401, 500], indirect=True)
def test_api_error_is_shown_without_the_key(
    app: Any,
    failing_api: MockAPI,
    fake_hub: list[dict[str, Any]],
    no_retry_wait: list[float],
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    outputs = app.run(5, KEY)

    message, scores, examples = outputs
    error_type = message.split(":", 1)[0]
    assert issubclass(getattr(opami_protect, error_type), OpamiProtectError), message
    if failing_api.status == 401:
        assert error_type == "UnauthorizedError"
        assert "The API key is missing, invalid or revoked." in message
    assert (scores, examples) == ("", "")
    assert failing_api.auth_headers  # the request was made, with the pasted key
    assert set(failing_api.auth_headers) == {"Bearer " + KEY}
    assert no_retry_wait == []  # 401 and 500 are not retried
    assert_key_not_leaked(app, outputs, capsys, caplog)


def test_key_the_sdk_refuses_makes_no_request(app: Any, api: MockAPI, loads: list[int]) -> None:
    bad = "opk" + "_with space"
    message, scores, examples = app.run(5, bad)
    assert message.startswith("OpamiProtectError: ")
    assert bad not in message
    assert (scores, examples) == ("", "")
    assert api.texts == []


def assert_no_traceback(out: str, err: str, caplog: pytest.LogCaptureFixture) -> None:
    assert "Traceback (most recent call last)" not in out
    assert "Traceback (most recent call last)" not in err
    assert not [record for record in caplog.records if record.exc_info]


# Any failure after the empty-key check comes back as scrubbed text; nothing leaves run().
@pytest.mark.parametrize("stage", ["load_sample", "clean", "score"])
def test_any_failure_is_returned_scrubbed(
    app: Any,
    api: MockAPI,
    loads: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    stage: str,
) -> None:
    caplog.set_level(logging.DEBUG)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"{stage} broke while using {KEY}")

    monkeypatch.setattr(app, stage, boom)

    outputs = app.run(5, f"  {KEY}  ")

    assert outputs == (f"RuntimeError: {stage} broke while using [your key]", "", "")
    if stage == "score":
        assert len(api.texts) == 3
        assert set(api.auth_headers) == {"Bearer " + KEY}
    else:
        assert api.texts == []
    out, err = assert_key_not_leaked(app, outputs, capsys, caplog)
    assert_no_traceback(out, err, caplog)


def test_non_sdk_error_inside_map_is_scrubbed(
    app: Any,
    api: MockAPI,
    loads: list[int],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"Illegal header value b'Bearer {KEY}'")

    monkeypatch.setattr(OpamiProtect, "protect", boom)

    outputs = app.run(5, KEY)

    assert outputs == ("RuntimeError: Illegal header value b'Bearer [your key]'", "", "")
    assert api.texts == []
    out, err = assert_key_not_leaked(app, outputs, capsys, caplog)
    assert_no_traceback(out, err, caplog)


def test_bad_row_count_is_returned_not_raised(app: Any, api: MockAPI, loads: list[int]) -> None:
    message, scores, examples = app.run(float("nan"), KEY)
    assert message.startswith("ValueError: ")
    assert (scores, examples) == ("", "")
    assert loads == []
    assert api.texts == []


def test_safe_error_scrubs_the_key(app: Any) -> None:
    exc = OpamiProtectError(f"refused {KEY} twice: {KEY}")
    assert app.safe_error(exc, KEY) == "OpamiProtectError: refused [your key] twice: [your key]"


# 6: one click cleans at most MAX_ROWS rows.
def test_space_caps_rows(app: Any, api: MockAPI, loads: list[int]) -> None:
    assert app.MAX_ROWS == 50
    app.run(10_000, KEY)
    assert loads == [50]
    app.run(0, KEY)
    assert loads == [50, 1]


# 7: the UI wiring.
def test_ui_wiring(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    gr = pytest.importorskip("gradio", reason="gradio is not installed: uv sync installs it with the dev group")

    demo = app.build_ui()

    clicks = [fn for fn in demo.fns.values() if fn.fn is app.run]
    assert len(clicks) == 1
    click = clicks[0]
    assert click.concurrency_limit == 1
    assert click.api_visibility == "private"  # not a public, named API endpoint
    rows, key = click.inputs
    assert isinstance(rows, gr.Slider)
    assert rows.maximum == app.MAX_ROWS
    assert isinstance(key, gr.Textbox)
    assert key.type == "password"
    assert key.label == "Your Opami API key"
    assert key.value == ""
    assert "copy" not in key.buttons
    blocks = list(demo.blocks.values())
    assert not [b for b in blocks if isinstance(b, gr.State)]
    assert not [b for b in blocks if isinstance(b, gr.Dataset)]  # what gr.Examples renders


# 8: the source never reads an environment key, and always gives the SDK the pasted one.
def test_space_source_never_reads_an_env_key() -> None:
    source = (ROOT / "space" / "app.py").read_text(encoding="utf-8")
    for banned in ("OPAMI_API_KEY", "os.environ", "getenv", "gr.State", "gr.Examples", "flagging"):
        assert banned not in source, banned
    calls = re.findall(r"OpamiProtect\(([^)]*)\)", source)
    assert calls
    assert all(call.startswith("api_key=") for call in calls), calls
    assert "show_error=False" in source
