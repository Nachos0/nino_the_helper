"""Tiny local OpenAI-compatible HTTP stub for deterministic CLI tests."""

from __future__ import annotations

import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def response_json(
    answer: str = "Test answer.",
    command: str = "",
    risk: str = "read-only",
    why: str = "",
) -> str:
    """Return the exact content string a real model would produce."""
    return json.dumps(
        {"answer": answer, "command": command, "risk": risk, "why": why},
        ensure_ascii=False,
    )


class FakeEndpoint:
    """Serve scripted /v1/chat/completions replies on a free localhost port."""

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies: deque[str] = deque(replies or [])
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send(200, {"status": "ok"})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    request = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send(400, {"error": {"message": "invalid JSON"}})
                    return
                with endpoint._lock:
                    endpoint.requests.append(request)
                    if not endpoint.replies:
                        self._send(500, {"error": {"message": "fake endpoint has no reply queued"}})
                        return
                    content = endpoint.replies.popleft()
                self._send(
                    200,
                    {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
                    },
                )

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "FakeEndpoint":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "FakeEndpoint":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def queue(self, *contents: str) -> None:
        with self._lock:
            self.replies.extend(contents)

    def last_request(self) -> dict[str, Any]:
        with self._lock:
            return self.requests[-1]
