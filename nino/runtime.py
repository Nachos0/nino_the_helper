"""On-demand / warm llama.cpp runtime and local HTTP client.

By default Nino starts `llama-server` for one request, bound to 127.0.0.1 on a
random free port, and shuts it down immediately afterwards. If a warm Nino-managed
server is already running (started via `nino wake`), Nino reuses it automatically.
No LM Studio dependency. No external network access. No proxy env vars used.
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
from typing import Any, Callable

from .config import Settings
from .errors import NinoError, RuntimeNotFoundError
from .model import ModelInfo

# Empty ProxyHandler: never route localhost model calls through a proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

STARTUP_TIMEOUT = 120.0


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
                "Pass --server PATH or set NINO_LLAMA_SERVER."
            )
        return candidate, "configured"

    bundled = bundled_server_path()
    if bundled.is_file():
        return bundled, "bundled"

    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path), "path"

    raise RuntimeNotFoundError(
        "llama-server was not found.\n"
        "Put the bundled runtime at vendor/llama.cpp/llama-server, install llama.cpp on PATH, "
        "or pass --server PATH / set NINO_LLAMA_SERVER."
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaConnection:
    """Connection to a llama.cpp server (warm reused or one-shot managed)."""

    def __init__(self, settings: Settings, model: ModelInfo):
        self.settings = settings
        self.model = model
        self.port: int | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log: Any = None
        self.server_path: Path | None = None
        self.server_source = ""
        self.api_base = ""
        self._startup = 0.0
        self.external = False
        self.reused_warm = False

        # Priority: explicit endpoint > warm server > managed one-shot
        endpoint = (settings.endpoint or "").strip().rstrip("/")
        if endpoint:
            self.api_base = endpoint if endpoint.endswith("/v1") else endpoint + "/v1"
            self.external = True
            self.server_source = "external endpoint"
        else:
            warm = self._find_warm_server()
            if warm:
                self.api_base = warm
                self.external = True
                self.reused_warm = True
                self.server_source = "warm server"
        self.chat_url = self.api_base + "/chat/completions" if self.api_base else ""

    def _find_warm_server(self) -> str | None:
        # Read state written by nino.server; only reuse if healthy.
        try:
            base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
            state_path = Path(base) / f"nino-{os.getuid()}" / "server.json"
            st = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        pid = int(st.get("pid") or 0)
        port = int(st.get("port") or 0)
        model = str(st.get("model") or "")
        if not pid or not port:
            return None
        # Ensure process is alive
        try:
            os.kill(pid, 0)
        except Exception:
            return None
        # Ensure same model (when configured)
        if self.settings.model:
            wanted = str(Path(self.settings.model).expanduser())
            if model and wanted and model != wanted and Path(wanted).exists():
                return None
        # Health check
        try:
            with _OPENER.open(f"http://127.0.0.1:{port}/health", timeout=0.4) as resp:
                body = resp.read(1024)
                if resp.status == 200 and b"ok" in body.lower():
                    return f"http://127.0.0.1:{port}/v1"
        except Exception:
            return None
        return None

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
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": "nino",
            "messages": messages,
            "temperature": self.settings.temperature if temperature is None else temperature,
            "top_p": top_p,
            "max_tokens": self.settings.max_tokens if max_tokens is None else max_tokens,
            "stream": bool(stream),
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
                if not stream:
                    raw = response.read()
                    return self._parse_non_stream(raw, started)
                return self._parse_stream(response, started, on_token=on_token)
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

    def _parse_non_stream(self, raw: bytes, started: float) -> ChatResult:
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

    def _parse_stream(self, response: Any, started: float, *, on_token: Callable[[str], None] | None) -> ChatResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        timings: dict[str, Any] = {}
        for raw_line in response:
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                if data_str == "[DONE]":
                    break
                continue
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(event.get("timings"), dict):
                timings = dict(event["timings"])
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            if not delta and isinstance(choice.get("message"), dict):
                delta = choice["message"]
            text = delta.get("content")
            if isinstance(text, str) and text:
                content_parts.append(text)
                if on_token:
                    on_token(text)
            reasoning = delta.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                reasoning_parts.append(reasoning)
            fr = choice.get("finish_reason")
            if fr:
                finish_reason = str(fr)
        elapsed = time.monotonic() - started
        return ChatResult(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            finish_reason=finish_reason,
            timings=timings,
            elapsed=elapsed,
            startup=self._startup,
        )
