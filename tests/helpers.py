"""Shared helpers for Nino's stdlib-only test suite."""

from __future__ import annotations

import os
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bin" / "nino"
DEFAULT_MODEL = (
    Path.home()
    / ".lmstudio/models/lmstudio-community/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf"
)
BUNDLED_RUNTIME = ROOT / "vendor" / "llama.cpp" / "llama-server"

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("NINO_")}
    env.pop("NO_COLOR", None)
    if extra:
        env.update(extra)
    return env


def run_cli(
    args: list[str],
    *,
    input_text: str | None = None,
    timeout: float = 180,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    kwargs: dict = {
        "text": True,
        "capture_output": True,
        "timeout": timeout,
        "cwd": str(ROOT),
        "env": clean_env(env),
    }
    if input_text is None:
        kwargs["stdin"] = subprocess.DEVNULL
    else:
        kwargs["input"] = input_text
    return subprocess.run([str(BIN), *args], **kwargs)


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text).replace("\r", "")


def live_model_available() -> bool:
    return (
        DEFAULT_MODEL.is_file()
        and BUNDLED_RUNTIME.is_file()
        and os.access(BUNDLED_RUNTIME, os.X_OK)
    )


def llama_server_pids() -> set[int]:
    """Return PIDs of running llama-server processes (via /proc, no shell)."""
    found: set[int] = set()
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        parts = [part for part in raw.split(b"\0") if part]
        if not parts:
            continue
        first = parts[0].decode("utf-8", "replace")
        if Path(first).name == "llama-server":
            found.add(int(entry.name))
    return found


def kill_pids(pids: set[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if not any(pid in llama_server_pids() for pid in pids):
            return
        time.sleep(0.05)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


class PtyProcess:
    """A child process attached to its own pseudo-terminal (controlling tty)."""

    def __init__(self, pid: int, fd: int, output: str = "") -> None:
        self.pid = pid
        self.fd = fd
        self.output = output
        self.status: int | None = None
        self._closed = False

    def _append(self, chunk: bytes) -> None:
        if chunk:
            self.output += chunk.decode("utf-8", "replace")

    def _drain(self) -> None:
        while True:
            ready, _, _ = select.select([self.fd], [], [], 0)
            if not ready:
                return
            try:
                chunk = os.read(self.fd, 8192)
            except OSError:
                return
            if not chunk:
                return
            self._append(chunk)

    def read_until(self, predicate, *, timeout: float = 120) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate(self.output):
                return self.output
            ready, _, _ = select.select([self.fd], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(self.fd, 8192)
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                self._append(chunk)
                continue
            if self.status is None:
                try:
                    pid, status = os.waitpid(self.pid, os.WNOHANG)
                except ChildProcessError:
                    self.status = 0
                    break
                if pid:
                    self.status = os.waitstatus_to_exitcode(status)
                    self._drain()
                    break
        if predicate(self.output):
            return self.output
        raise AssertionError(
            f"timed out waiting for pty output ({timeout}s); status={self.status}\n"
            f"--- output ---\n{strip_ansi(self.output)[-4000:]}"
        )

    def send(self, data: str) -> None:
        os.write(self.fd, data.encode("utf-8"))

    def wait(self, *, timeout: float = 30) -> int:
        if self.status is not None:
            return self.status
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                pid, status = os.waitpid(self.pid, os.WNOHANG)
            except ChildProcessError:
                self.status = 0
                break
            if pid:
                self.status = os.waitstatus_to_exitcode(status)
                break
            # Drain output so the child cannot block on a full pty buffer.
            ready, _, _ = select.select([self.fd], [], [], 0.05)
            if ready:
                try:
                    chunk = os.read(self.fd, 8192)
                except OSError:
                    chunk = b""
                if chunk:
                    self._append(chunk)
        if self.status is None:
            self.kill()
            raise AssertionError(
                f"pty child did not exit in {timeout}s:\n{strip_ansi(self.output)[-4000:]}"
            )
        self._drain()
        return self.status

    def kill(self) -> None:
        if self.status is None:
            try:
                os.killpg(os.getpgid(self.pid), signal.SIGKILL)
            except OSError:
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                _, status = os.waitpid(self.pid, 0)
                self.status = os.waitstatus_to_exitcode(status)
            except ChildProcessError:
                self.status = -9
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self.fd)
            except OSError:
                pass


def spawn_pty(args: list[str], *, env: dict[str, str] | None = None) -> PtyProcess:
    pid, fd = pty.fork()
    if pid == 0:  # child
        try:
            os.chdir(str(ROOT))
            os.execvpe(str(args[0]), [str(a) for a in args], env or clean_env())
        except Exception as exc:  # pragma: no cover - only on broken test setup
            try:
                os.write(2, f"exec failed: {exc}\n".encode())
            finally:
                os._exit(127)
    return PtyProcess(pid, fd)


def which(name: str) -> bool:
    return shutil.which(name) is not None
