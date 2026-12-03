"""Shared fixtures: no network, a fake key, the local mock API and the fixture rows."""

from __future__ import annotations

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
