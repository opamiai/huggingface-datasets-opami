"""Shared fixtures: no network, a fake key, the local mock API and the fixture rows."""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mock_api import MockAPI  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "sample.jsonl"

# What the recipe prints for the three fixture rows against the mock API.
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


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every connection that is not to this machine."""
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            host = str(address[0])
            try:
                local = ipaddress.ip_address(host.split("%")[0]).is_loopback
            except ValueError:
                local = False
            if not local:
                raise OSError(f"network access blocked in tests: {host}")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    with MockAPI() as mock:
        monkeypatch.setenv("OPAMI_API_KEY", "test-not-a-real-key")
        monkeypatch.setenv("OPAMI_BASE_URL", mock.base_url)
        yield mock


def fixture_rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Make datasets.load_dataset return the local fixture; record its arguments."""
    import datasets

    calls: list[dict[str, Any]] = []

    def load_dataset(path: str, **kwargs: Any) -> Any:
        calls.append({"path": path, **kwargs})
        return datasets.Dataset.from_list(fixture_rows())

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    return calls


def load_space_app() -> Any:
    """Load space/app.py as a fresh module (it is not a package)."""
    spec = importlib.util.spec_from_file_location("space_app", ROOT / "space" / "app.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
