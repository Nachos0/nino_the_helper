"""Terminal UI: concise rendering, approval prompts, and JSON output.

All output is plain text with optional ANSI color. Approval is read from the
controlling terminal (`/dev/tty`) so `some-command | nino fix` can still ask
before running anything, while piped or `--json` output never prompts.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import textwrap
from typing import TextIO

from .engine import NinoAnswer
from .safety import Risk

_RESET = "\x1b[0m"
_CODES = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
}


def _isatty(stream: TextIO) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def color_enabled(stream: TextIO = sys.stdout, *, no_color: bool = False) -> bool:
    """ANSI color only on a TTY, and never with --no-color or NO_COLOR."""
    if no_color or "NO_COLOR" in os.environ:
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return _isatty(stream)


def _tty_available() -> bool:
    if _isatty(sys.stdin):
        return True
    try:
        fd = os.open("/dev/tty", os.O_RDWR)
    except OSError:
        return False
    os.close(fd)
    return True


def interactive_output(stream: TextIO = sys.stdout) -> bool:
    """True when we can show an answer and ask on a real terminal.

    Piped stdout means non-interactive (e.g. piped output), while
    piped stdin with a terminal stdout is still interactive (`cmd | nino fix`).
    """
    return _isatty(stream) and _tty_available()


def paint(text: str, style: str, enabled: bool) -> str:
    if not enabled or style not in _CODES:
        return text
    return f"\x1b[{_CODES[style]}m{text}{_RESET}"


def _terminal_width() -> int:
    try:
        columns = shutil.get_terminal_size((88, 24)).columns
    except Exception:
        columns = 88
    return max(56, min(int(columns), 100))


def wrap_text(text: str, width: int | None = None, *, indent: str = "") -> str:
    width = width or _terminal_width()
    available = max(20, width - len(indent))
    paragraphs = [p.strip() for p in text.strip().split("\n\n") if p.strip()]
    rendered = []
    for paragraph in paragraphs:
        rendered.append(
            textwrap.fill(
                paragraph,
                width=available,
                break_long_words=False,
                break_on_hyphens=False,
                initial_indent=indent,
                subsequent_indent=indent,
            )
        )
    return "\n\n".join(rendered)


def risk_style(risk: Risk) -> str:
    if risk >= Risk.DESTRUCTIVE:
        return "red"
    if risk == Risk.MODIFIES:
        return "yellow"
    return "green"


def format_run_hint(command: str) -> str:
    # Avoid unnecessary quotes for simple commands.
    try:
        needs_quote = shlex.split(command) != command.split() or any(ch in command for ch in "\n\t\"'")
    except Exception:
        needs_quote = True
    cmd = shlex.quote(command) if needs_quote else command
    return f"Run it with: nino run {cmd}"


class Status:
    """One-line progress notice on stderr; erased on a colored TTY."""

    def __init__(
        self,
        message: str,
        *,
        stream: TextIO = sys.stderr,
        enabled: bool = False,
        clear: bool = False,
    ) -> None:
        self.message = message
        self.stream = stream
        self.enabled = enabled
        self.clear = clear
        self._active = False

    def __enter__(self) -> "Status":
        if self.enabled:
            self._active = True
            if self.clear:
                self.stream.write(self.message)
            else:
                self.stream.write(self.message + "\n")
            self.stream.flush()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._active and self.clear:
            self.stream.write("\r\x1b[K")
            self.stream.flush()
        self._active = False


def render_header(distro_label: str, model_label: str, *, color: bool, out: TextIO) -> None:
    title = f"Nino · {distro_label} · {model_label}"
    line = "─" * min(len(title), _terminal_width())
    out.write(paint(title, "bold", color) + "\n")
    out.write(paint(line, "dim", color) + "\n")


def render_command(
    command: str,
    risk: Risk,
    *,
    why: str = "",
    blocked: str | None = None,
    adjustment: str | None = None,
    color: bool,
    out: TextIO,
) -> None:
    width = _terminal_width()
    inner = max(20, width - 4)
    out.write("\n")
    wrapped = textwrap.wrap(
        command,
        width=inner,
        break_long_words=True,
        break_on_hyphens=False,
        subsequent_indent="    ",
    ) or [command]
    for i, line in enumerate(wrapped):
        prefix = paint("  $ ", "cyan", color) if i == 0 else "    "
        out.write(prefix + paint(line, "bold", color) + "\n")
    if adjustment:
        out.write(wrap_text(adjustment, width, indent="  ") + "\n")
    risk_label = risk.label
    risk_text = f"  Risk: {risk_label}"
    line = paint(risk_text, risk_style(risk), color)
    if why and not blocked:
        line += paint(f" — {why}", "dim", color)
    out.write(line + "\n")
    if blocked:
        out.write(wrap_text(f"Blocked: {blocked}", width, indent="  ") + "\n")
        out.write(paint("  Nino refuses to run this.", "red", color) + "\n")


def render_answer(
    answer: NinoAnswer,
    *,
    color: bool = False,
    out: TextIO = sys.stdout,
    model_label: str | None = None,
) -> None:
    width = _terminal_width()
    model_name = model_label or _short_model(answer.model_path)
    render_header(answer.distro.label, model_name, color=color, out=out)
    out.write("\n")
    if answer.answer:
        out.write(wrap_text(answer.answer, width) + "\n")
    if answer.command:
        render_command(
            answer.command,
            answer.risk,
            why=answer.why,
            blocked=answer.blocked,
            adjustment=answer.adjustment,
            color=color,
            out=out,
        )
    out.flush()


def _short_model(model_path: str) -> str:
    if not model_path:
        return "local model"
    name = os.path.basename(model_path)
    return name[:44] + ("…" if len(name) > 44 else "")


def render_run_preview(
    command: str,
    risk: Risk,
    *,
    blocked: str | None = None,
    color: bool = False,
    out: TextIO = sys.stdout,
) -> None:
    render_header("command preview", "local safety check", color=color, out=out)
    render_command(
        command,
        risk,
        why="",
        blocked=blocked,
        adjustment=None,
        color=color,
        out=out,
    )
    out.flush()


def render_hint(text: str, *, color: bool = False, out: TextIO = sys.stdout) -> None:
    out.write(paint(f"  {text}", "dim", color) + "\n")
    out.flush()


def render_json(payload: dict, *, out: TextIO = sys.stdout) -> None:
    out.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    out.flush()


# ----------------------------------------------------------------- approval

def approval_prompt(risk: Risk) -> str:
    if risk >= Risk.DESTRUCTIVE:
        return "Potentially destructive. Type 'yes' to run: "
    if risk == Risk.MODIFIES:
        return "Modifies your system. Type 'yes' to run: "
    return "Run this read-only command? [y/N] "


def approval_matches(risk: Risk, raw: str | None) -> bool:
    answer = (raw or "").strip().lower()
    if risk == Risk.READ_ONLY:
        return answer in {"y", "yes"}
    return answer == "yes"


def prompt_line(prompt: str) -> str | None:
    """Read a line from the controlling terminal, or None if unavailable."""
    try:
        with open("/dev/tty", "r+", encoding="utf-8", errors="replace") as tty:
            tty.write(prompt)
            tty.flush()
            line = tty.readline()
            return line
    except OSError:
        pass
    if _isatty(sys.stdin):
        try:
            sys.stdout.write(prompt)
            sys.stdout.flush()
            line = sys.stdin.readline()
            return line
        except (OSError, EOFError):
            return ""
    return None


def confirm(risk: Risk, *, interactive: bool) -> bool | None:
    """Ask for approval. True=approved, False=declined, None=cannot ask."""
    if not interactive:
        return None
    try:
        raw = prompt_line(approval_prompt(risk))
    except KeyboardInterrupt:
        sys.stdout.write("\n")
        sys.stdout.flush()
        return False
    if raw is None:
        return None
    return approval_matches(risk, raw)
