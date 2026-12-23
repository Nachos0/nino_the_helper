"""On-demand llama.cpp runtime and local HTTP client.

By default Nino starts `llama-server` for one request, bound to 127.0.0.1 on a
random free port, and shuts it down immediately afterwards. No daemon, no
external network access, and no proxy environment variables are used.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import NinoError, RuntimeNotFoundError
from .model import ModelInfo

# Empty ProxyHandler: never route localhost model calls through a proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

STARTUP_TIMEOUT = 40.0


@dataclass
class ChatResult:
    content: str
    reasoning: str = ""
    finish_reason: str | None = None
    timings: dict[str, Any] = field(default_factory=dict)
    elapsed: float = 0.0
    startup: float = 0.0


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def bundled_server_path() -> Path:
    return project_root() / "vendor" / "llama.cpp" / "llama-server"


def find_runtime_server(configured: str | None = None) -> tuple[Path, str]:
    """Locate llama-server: explicit/env, bundled, then PATH."""
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_dir():
            candidate = candidate / "llama-server"
        if not candidate.is_file():
            raise RuntimeNotFoundError(
                f"llama-server not found at {candidate}\n"
                "Set NINO_LLAMA_SERVER or --server to a valid llama-server executable."
            )
        if not os.access(candidate, os.X_OK):
            raise RuntimeNotFoundError(f"llama-server is not executable: {candidate}")
        return candidate, "configured"

    bundled = bundled_server_path()
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return bundled, "bundled"

    found = shutil.which("llama-server")
    if found:
        return Path(found), "PATH"

    raise RuntimeNotFoundError(
        "No llama-server runtime found.\n"
        "Place a llama.cpp build in vendor/llama.cpp/ (with llama-server)\n"
        "or install llama.cpp and set NINO_LLAMA_SERVER=/path/to/llama-server."
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def normalize_endpoint(endpoint: str) -> tuple[str, str]:
    """Return (api_base, chat_url) for a user-supplied NINO_ENDPOINT."""
    value = endpoint.strip().rstrip("/")
    if value.endswith("/chat/completions"):
        chat_url = value
        base = value[: -len("/chat/completions")]
    elif value.endswith("/v1"):
        base = value
        chat_url = value + "/chat/completions"
    else:
        base = value + "/v1"
        chat_url = base + "/chat/completions"
    return base, chat_url


class LlamaConnection:
    """A managed on-demand llama-server or an optional external endpoint."""

    def __init__(self, settings: Settings, model: ModelInfo) -> None:
        self.settings = settings
        self.model = model
        self.external = bool(settings.endpoint)
        self.server_path: Path | None = None
        self.server_source: str = "external" if self.external else ""
        self.port: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: Any = None
        self._startup = 0.0
        if self.external:
            self.api_base, self.chat_url = normalize_endpoint(settings.endpoint or "")
        else:
            self.api_base = ""
            self.chat_url = ""

    @property
    def startup_seconds(self) -> float:
        return self._startup

    def __enter__(self) -> "LlamaConnection":
        if self.external:
            return self
        self._start_server()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _log_tail(self, limit: int = 1600) -> str:
        if self._log is None:
            return ""
        try:
            self._log.flush()
            self._log.seek(0)
            data = self._log.read()
            if isinstance(data, bytes):
                data = data.decode("utf-8", "replace")
            return data[-limit:].strip()
        except Exception:
            return ""

    def _start_server(self) -> None:
        self.server_path, self.server_source = find_runtime_server(self.settings.server)
        self.port = _free_port()
        threads = self.settings.resolved_threads()
        self._log = tempfile.TemporaryFile(mode="w+b")
        cmd = [
            str(self.server_path),
            "-m", str(self.model.path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self.settings.ctx_size),
            "--parallel", "1",
            "--threads", str(threads),
            "--threads-batch", str(threads),
            "--no-webui",
            "--reasoning", "off",
            "--alias", "nino",
        ]
        if self.settings.debug:
            print(f"[nino] starting: {' '.join(cmd)}", flush=True)
        started = time.monotonic()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        except OSError as exc:
            self.close()
            raise NinoError(f"Could not start llama-server at {self.server_path}: {exc}") from exc

        self.api_base = f"http://127.0.0.1:{self.port}/v1"
        self.chat_url = self.api_base + "/chat/completions"
        health_url = f"http://127.0.0.1:{self.port}/health"
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                rc = proc.returncode if proc is not None else None
                tail = self._log_tail()
                self.close()
                detail = f"\n{tail}" if tail else ""
                hint = ""
                if rc in (132, 4):
                    hint = "\nThe runtime used an unsupported CPU instruction (SIGILL). Use the bundled baseline-compatible build or rebuild llama.cpp for this CPU."
                raise NinoError(f"llama-server exited during startup (status {rc}).{hint}{detail}")
            try:
                with _OPENER.open(health_url, timeout=0.75) as response:
                    body = response.read(4096)
                    if response.status == 200 and b"ok" in body.lower():
                        self._startup = time.monotonic() - started
                        return
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                pass
            time.sleep(0.05)

        tail = self._log_tail()
        self.close()
        raise NinoError(
            f"llama-server did not become ready within {STARTUP_TIMEOUT:.0f}s."
            + (f"\n{tail}" if tail else "")
        )

    def close(self) -> None:
        proc = self._proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except (ProcessLookupError, PermissionError, OSError):
                        proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except (ProcessLookupError, PermissionError, OSError):
                            proc.kill()
                        try:
                            proc.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            pass
                else:
                    proc.wait(timeout=1)
            except Exception:
                pass
            self._proc = None
        log = self._log
        if log is not None:
            try:
                log.close()
            except Exception:
                pass
            self._log = None

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float = 0.9,
        stop: list[str] | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": "nino",
            "messages": messages,
            "temperature": self.settings.temperature if temperature is None else temperature,
            "top_p": top_p,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if schema is not None:
            payload["response_format"] = schema
        if stop:
            payload["stop"] = stop
        request = urllib.request.Request(
            self.chat_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        try:
            with _OPENER.open(request, timeout=self.settings.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                body = exc.read().decode("utf-8", "replace")
                parsed = json.loads(body)
                detail = str(parsed.get("error", {}).get("message") or parsed.get("error") or body)
            except Exception:
                detail = str(exc)
            raise NinoError(f"Local model request failed (HTTP {exc.code}): {detail[:800]}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise NinoError(f"Could not reach the local model at {self.chat_url}: {reason}") from exc
        elapsed = time.monotonic() - started

        try:
            data = json.loads(raw.decode("utf-8", "replace"))
        except json.JSONDecodeError as exc:
            raise NinoError(f"Local model returned invalid JSON over HTTP: {raw[:300]!r}") from exc
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise NinoError("Local model returned no choices.")
        choice = choices[0] or {}
        message = choice.get("message") or {}
        return ChatResult(
            content=str(message.get("content") or ""),
            reasoning=str(message.get("reasoning_content") or ""),
            finish_reason=choice.get("finish_reason"),
            timings=dict(data.get("timings") or {}),
            elapsed=elapsed,
            startup=self._startup,
        )
