"""A local stand-in for POST /v1/detect (output "placeholders"), for the tests.

It finds a fixed list of strings, longest first, so the results on the fixture
are known in advance. It records the full Authorization header of every
request (`auth_headers`), so the tests can prove which key was sent, and
whether a Bearer header was there (`authorized`). Only test keys ever reach it.

`MockAPI(status=401)` (or 500, ...) answers every request with that status and
a body in the API's error shape, `{"error": {"code": ..., "message": ...}}`.
Like the real API, it answers 413 `text_too_long` to a text over 20,000 characters.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# text -> (type, placeholder label)
ENTITIES: dict[str, tuple[str, str]] = {
    "Ana Silva": ("person.name.full", "PERSON"),
    "Bruno Costa": ("person.name.full", "PERSON"),
    "GB29NWBK60161331926819": ("banking.IBAN", "IBAN"),
    "+44 20 7946": ("contact.phone", "PHONE"),  # stops short of the whole number on purpose
    "INV-2041": ("banking.invoice", "INVOICE"),  # not labelled in the fixture
}


def find(text: str) -> list[dict[str, Any]]:
    taken = [False] * len(text)
    found = []
    for needle in sorted(ENTITIES, key=len, reverse=True):
        start = text.find(needle)
        while start != -1:
            end = start + len(needle)
            if not any(taken[start:end]):
                taken[start:end] = [True] * (end - start)
                found.append({"start": start, "end": end, "text": needle, "type": ENTITIES[needle][0]})
            start = text.find(needle, end)
    return sorted(found, key=lambda d: d["start"])


def detect(body: dict[str, Any]) -> dict[str, Any]:
    text = body["text"]
    detections = find(text)
    numbers: dict[str, int] = {}
    ids: dict[str, str] = {}
    placeholders = []
    out, last = [], 0
    for d in detections:
        if d["text"] not in ids:
            label = ENTITIES[d["text"]][1]
            numbers[label] = numbers.get(label, 0) + 1
            ids[d["text"]] = f"{d['type']}#{len(ids) + 1}"
            placeholders.append(
                {
                    "placeholder": f"[{label}_{numbers[label]}]",
                    "entity_id": ids[d["text"]],
                    "type": d["type"],
                    "text": d["text"],
                }
            )
        d["entity_id"] = ids[d["text"]]
        badge = next(p["placeholder"] for p in placeholders if p["text"] == d["text"])
        out += [text[last : d["start"]], badge]
        last = d["end"]
    out.append(text[last:])
    result: dict[str, Any] = {
        "request_id": "req_mock",
        "model": body.get("model", "protect-v1"),
        "detections": detections,
        "usage": {"characters": len(text), "cost_eur": "0"},
    }
    if body.get("output") == "placeholders":
        result["placeholder_text"] = "".join(out)
        result["placeholders"] = placeholders
    return result


ERRORS: dict[int, tuple[str, str]] = {
    401: ("unauthorized", "The API key is missing, invalid or revoked."),
    413: ("text_too_long", "The text is longer than 20,000 characters."),
    500: ("internal_error", "Something went wrong on our side."),
}


def error_body(status: int) -> dict[str, Any]:
    code, message = ERRORS.get(status, ("error", f"HTTP {status}"))
    return {"error": {"code": code, "message": message}}


class MockAPI:
    def __init__(self, status: int | None = None) -> None:
        self.texts: list[str] = []
        self.authorized: list[bool] = []
        self.auth_headers: list[str] = []
        self.status = status
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.texts.append(body["text"])
                auth = self.headers.get("Authorization", "")
                api.auth_headers.append(auth)
                api.authorized.append(auth.startswith("Bearer "))
                if len(body["text"]) > 20000:
                    status, data = 413, json.dumps(error_body(413)).encode()
                elif api.status is not None:
                    status, data = api.status, json.dumps(error_body(api.status)).encode()
                elif self.path == "/v1/detect":
                    status, data = 200, json.dumps(detect(body)).encode()
                else:
                    status, data = 404, json.dumps(error_body(404)).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> MockAPI:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()
