"""Optional self-managed warm llama-server (local-only, no LM Studio).

This keeps one local llama-server alive for fast repeated queries. It is
explicitly controlled via `nino wake/status/sleep`; question commands reuse a
running server when present. No duplicate instances are created.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import NinoError
from .model import ModelInfo, discover_model
from .runtime import _OPENER, find_runtime_server

DEFAULT_TTL = 300


def _state_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or "/tmp"
    return Path(base) / f"nino-{os.getuid()}"


def _state_path() -> Path:
    return _state_dir() / "server.json"


def _log_path() -> Path:
    return _state_dir() / "server.log"


def _read_state() -> dict[str, Any] | None:
    try:
        return json.loads(_state_path().read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_state(data: dict[str, Any]) -> None:
    d = _state_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = _state_path()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _remove_state() -> None:
    try:
        _state_path().unlink()
    except FileNotFoundError:
        pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _health_ok(port: int, timeout: float = 0.5) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    try:
        with _OPENER.open(url, timeout=timeout) as resp:
            body = resp.read(4096)
            return resp.status == 200 and b"ok" in body.lower()
    except Exception:
        return False


def _models_ok(port: int, timeout: float = 0.5) -> bool:
    # llama-server also exposes /v1/models; health is enough, but this is a fallback
    url = f"http://127.0.0.1:{port}/v1/models"
    try:
        with _OPENER.open(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


@dataclass
class WarmServerStatus:
    running: bool = False
    pid: int | None = None
    port: int | None = None
    model: str = ""
    endpoint: str = ""
    ttl_seconds: int = DEFAULT_TTL
    started_at: float = 0.0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "pid": self.pid,
            "port": self.port,
            "model": self.model,
            "endpoint": self.endpoint,
            "ttl_seconds": self.ttl_seconds,
            "started_at": self.started_at,
            "detail": self.detail,
        }


def status() -> WarmServerStatus:
    st = _read_state()
    if not st:
        return WarmServerStatus(running=False, detail="No warm Nino server is running.")
    pid = int(st.get("pid") or 0)
    port = int(st.get("port") or 0)
    model = str(st.get("model") or "")
    ttl = int(st.get("ttl_seconds") or DEFAULT_TTL)
    started_at = float(st.get("started_at") or 0)
    endpoint = f"http://127.0.0.1:{port}/v1" if port else ""
    if not pid or not _pid_alive(pid):
        _remove_state()
        return WarmServerStatus(running=False, detail="Warm server was not running (stale state cleaned).")
    if port and _health_ok(port):
        return WarmServerStatus(True, pid, port, model, endpoint, ttl, started_at, "Warm server is ready.")
    # process exists but not healthy; may be loading
    return WarmServerStatus(False, pid, port, model, endpoint, ttl, started_at, "Warm server process exists but is not healthy.")


def stop() -> WarmServerStatus:
    st = status()
    pid = st.pid
    if not pid or not _pid_alive(pid):
        _remove_state()
        return WarmServerStatus(running=False, detail="No warm server to stop.")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        _remove_state()
        return WarmServerStatus(running=False, detail="Warm server was already stopped.")
    # wait briefly
    for _ in range(50):
        if not _pid_alive(pid):
            break
        time.sleep(0.1)
    if _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _remove_state()
    return WarmServerStatus(running=False, detail="Warm server stopped.")


def start(settings: Settings, *, ttl: int = DEFAULT_TTL) -> WarmServerStatus:
    existing = status()
    if existing.running:
        # Reuse if same model (or unspecified) and healthy.
        return existing

    # Clean stale state/process.
    if existing.pid and _pid_alive(existing.pid) and not existing.running:
        stop()

    model = discover_model(settings.model)
    server_path, source = find_runtime_server(settings.server)
    # pick free port
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    threads = settings.resolved_threads()
    cmd = [
        str(server_path),
        "-m", str(model.path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx-size", str(min(settings.ctx_size, 4096)),
        "--parallel", "1",
        "--threads", str(threads),
        "--threads-batch", str(threads),
        "--no-webui",
        "--reasoning", "off",
        "--alias", "nino",
    ]

    # Auto-unload after TTL via timeout(1) if available; otherwise run without TTL.
    timeout_bin = None
    for cand in ("/usr/bin/timeout", "/bin/timeout"):
        if os.path.exists(cand):
            timeout_bin = cand
            break
    if timeout_bin:
        cmd = [timeout_bin, "--signal=TERM", str(int(ttl)), *cmd]

    _state_dir().mkdir(parents=True, exist_ok=True)
    logf = open(_log_path(), "ab")
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        try:
            logf.close()
        except Exception:
            pass

    state = {
        "pid": proc.pid,
        "port": port,
        "model": str(model.path),
        "model_name": model.display_name,
        "endpoint": f"http://127.0.0.1:{port}/v1",
        "ttl_seconds": int(ttl),
        "started_at": time.time(),
        "runtime": source,
    }
    _write_state(state)

    # wait for readiness (cold load)
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            _remove_state()
            try:
                tail = _log_path().read_bytes()[-1200:].decode("utf-8", "replace")
            except Exception:
                tail = ""
            raise NinoError(f"Warm server exited during startup (status {proc.returncode}).\n{tail}".strip())
        if _health_ok(port):
            return status()
        time.sleep(0.1)

    stop()
    raise NinoError("Warm server did not become ready in time. Run `nino wake --debug` or check logs at " + str(_log_path()))


def ensure_running(settings: Settings, *, ttl: int = DEFAULT_TTL) -> WarmServerStatus:
    st = status()
    if st.running:
        return st
    return start(settings, ttl=ttl)
