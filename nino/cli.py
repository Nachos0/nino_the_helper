"""Command-line interface for Nino."""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from typing import Any, Sequence, TextIO

from . import __version__
from .config import Settings
from .diagnostics import collect_report, render_report
from .distro import detect_distro
from .engine import NinoAnswer, clean_command, generate_answer
from .errors import NinoError
from .model import discover_model
from .runtime import LlamaConnection
from .safety import block_reason, classify_risk, execute_command
from .server import ensure_running, status as server_status, stop as server_stop
from .ui import (
    Status,
    color_enabled,
    confirm,
    format_run_hint,
    interactive_output,
    paint,
    render_command,
    render_answer,
    render_hint,
    render_json,
    render_run_preview,
)

EXAMPLES = """examples:
  nino ask "why is pacman -Sy dangerous?"
  nino explain "ss -tulpn | grep 8080"
  cat build.log | nino fix --command "make"
  nino run "sudo pacman -Syu"
  nino status
  nino wake
  nino sleep
"""


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _add_common(parser: argparse.ArgumentParser, *, suppress: bool) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--model", metavar="PATH", default=default, help="GGUF model file or directory (default: local Qwen3.5-2B; also NINO_MODEL)")
    parser.add_argument("--server", metavar="PATH", default=default, help="llama-server executable (default: bundled runtime; also NINO_LLAMA_SERVER)")
    parser.add_argument("--threads", metavar="N", type=_positive_int, default=default, help="CPU threads for llama-server (default: physical cores)")
    parser.add_argument("--ttl", metavar="SEC", type=_positive_int, default=default, help="Warm-server idle TTL seconds for wake (default: 300; also NINO_TTL)")
    parser.add_argument("--json", dest="json_output", action="store_true", default=argparse.SUPPRESS if suppress else False, help="print machine-readable JSON and never prompt or execute")
    parser.add_argument("--no-color", dest="no_color", action="store_true", default=argparse.SUPPRESS if suppress else False, help="disable ANSI color")
    parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS if suppress else None, help="show runtime details, timings, and references on stderr")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nino",
        description="Nino - a lightweight, local-first Linux terminal assistant. Previews every suggested command and only runs it after your approval.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"nino {__version__}")
    _add_common(parser, suppress=False)

    sub = parser.add_subparsers(dest="subcommand", metavar="COMMAND")

    p_ask = sub.add_parser("ask", help="ask a Linux question")
    _add_common(p_ask, suppress=True)
    p_ask.add_argument("question", nargs="*", help="question text (or pipe it on stdin)")

    p_explain = sub.add_parser("explain", help="explain a shell command")
    _add_common(p_explain, suppress=True)
    p_explain.add_argument("command", nargs="*", help="command to explain (quote it)")

    p_fix = sub.add_parser("fix", help="diagnose a terminal error and suggest a fix")
    _add_common(p_fix, suppress=True)
    p_fix.add_argument("--command", dest="failed_command", metavar="CMD", help="the command that failed, if known")
    p_fix.add_argument("error", nargs="*", help="error text (or pipe it on stdin)")

    p_run = sub.add_parser("run", aliases=["apply"], help="preview and run a command after explicit approval")
    _add_common(p_run, suppress=True)
    p_run.add_argument("command", nargs="*", metavar="COMMAND", help="command to run (quote it)")

    p_doctor = sub.add_parser("doctor", help="check local setup; --test runs a real model request")
    _add_common(p_doctor, suppress=True)
    p_doctor.add_argument("--test", action="store_true", help="send a real short request to the model")

    p_status = sub.add_parser("status", help="show warm-server/model availability (no model load)")
    _add_common(p_status, suppress=True)

    p_wake = sub.add_parser("wake", help="start/reuse the warm local model server (sets idle TTL)")
    _add_common(p_wake, suppress=True)

    p_sleep = sub.add_parser("sleep", help="stop the warm local model server now (free memory)")
    _add_common(p_sleep, suppress=True)

    return parser


def _resolve_input(parts: Sequence[str], mode: str, stdin: TextIO) -> str:
    if parts:
        text = " ".join(parts).strip()
    elif not stdin.isatty():
        text = stdin.read().strip()
    else:
        text = ""
    if not text:
        examples = {
            "ask": 'Ask a question, for example: nino ask "how do I list open ports?"',
            "explain": 'Give a command to explain, for example: nino explain "tar -xzf file.tar.gz"',
            "fix": 'Give error text, for example: cmd | nino fix --command "make"',
        }
        raise NinoError(examples.get(mode, "No input given."))
    return text


def _debug(settings: Settings, message: str) -> None:
    if settings.debug:
        print(f"[nino debug] {message}", file=sys.stderr, flush=True)


def _report_error(exc: BaseException, *, json_mode: bool, no_color: bool, debug: bool) -> int:
    if json_mode:
        render_json({"ok": False, "error": str(exc)})
        return 1
    color = color_enabled(sys.stderr, no_color=no_color)
    lines = str(exc).splitlines() or [str(exc)]
    sys.stderr.write(paint("nino: error: ", "red", color) + lines[0] + "\n")
    for line in lines[1:]:
        sys.stderr.write("  " + line + "\n")
    if debug and not isinstance(exc, NinoError):
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stderr)
    return 1


def _execute_approved(command: str, *, settings: Settings) -> int:
    _debug(settings, f"executing approved command: {command}")
    if sys.stderr.isatty():
        color_err = color_enabled(sys.stderr, no_color=settings.no_color)
        sys.stderr.write(paint("Running…", "dim", color_err) + "\n")
        sys.stderr.flush()
    code = execute_command(command)
    if code != 0:
        sys.stderr.write(f"nino: command exited with status {code}.\n")
        sys.stderr.flush()
    return code


def _cmd_status(args: argparse.Namespace, settings: Settings) -> int:
    st = server_status()
    payload = {"ok": True, "warm_server": st.to_dict(), "model_default": settings.model, "ttl_s": settings.ttl, "version": __version__}
    if settings.json_output:
        render_json(payload)
        return 0
    color = color_enabled(sys.stdout, no_color=settings.no_color)
    print(paint("Nino status", "bold", color))
    if st.running:
        print(f"Warm server: running (pid {st.pid}, port {st.port})")
        print(f"Endpoint:    {st.endpoint}")
        print(f"Model:       {st.model}")
        print(f"TTL:         {st.ttl_seconds}s (auto-stop via timeout)")
    else:
        print("Warm server: not running")
        print(paint(st.detail, "dim", color))
        print(paint(f"Tip: run `nino wake` to preload the model (TTL {settings.ttl}s).", "dim", color))
    return 0


def _cmd_wake(args: argparse.Namespace, settings: Settings) -> int:
    was = server_status()
    st = ensure_running(settings, ttl=settings.ttl)
    cold = not was.running
    payload = {"ok": True, "cold_start": cold, "warm_server": st.to_dict()}
    if settings.json_output:
        render_json(payload)
        return 0
    color = color_enabled(sys.stdout, no_color=settings.no_color)
    if cold:
        print(paint("Model loaded (warm server started).", "green", color))
    else:
        print(paint("Model already loaded (warm server reused).", "green", color))
    print(f"Endpoint: {st.endpoint}")
    print(f"Model:    {st.model}")
    print(paint(f"Idle TTL: {st.ttl_seconds}s (auto-stops to save memory).", "dim", color))
    return 0


def _cmd_sleep(args: argparse.Namespace, settings: Settings) -> int:
    st = server_stop()
    payload = {"ok": True, "warm_server": st.to_dict()}
    if settings.json_output:
        render_json(payload)
        return 0
    color = color_enabled(sys.stdout, no_color=settings.no_color)
    print(paint("Warm server stopped (memory freed).", "green", color))
    print(paint("Next question will cold-start unless you run `nino wake`.", "dim", color))
    return 0


def _cmd_suggest(args: argparse.Namespace, settings: Settings) -> int:
    mode = args.subcommand
    if mode == "ask":
        raw_parts = args.question
    elif mode == "explain":
        raw_parts = args.command
    else:
        raw_parts = args.error

    text = _resolve_input(raw_parts, mode, sys.stdin)
    failed_command: str | None = None
    if mode == "fix":
        raw_failed = getattr(args, "failed_command", None)
        if isinstance(raw_failed, str) and raw_failed.strip():
            failed_command = raw_failed.strip()

    distro = detect_distro()
    model = discover_model(settings.model)
    warm = server_status()
    cold_start = not warm.running and not settings.endpoint

    _debug(settings, f"mode={mode} distro={distro.label} model={model.path} threads={settings.resolved_threads()} warm={warm.running}")

    color = color_enabled(sys.stdout, no_color=settings.no_color)
    status_enabled = (not settings.json_output) and sys.stderr.isatty()
    status_clear = status_enabled and color_enabled(sys.stderr, no_color=settings.no_color)
    status_message = "Thinking locally…" if warm.running or settings.endpoint else "Loading model + thinking (cold start)…"

    # Streaming: show answer text as it arrives (human TTY only).
    use_stream = (not settings.json_output) and sys.stdout.isatty()
    stream_buf = ""
    printed_answer = ""

    def _extract_partial_answer(buf: str) -> str:
        m = re.search(r'"answer"\s*:\s*"', buf)
        if not m:
            return ""
        rest = buf[m.end():]
        out: list[str] = []
        i = 0
        while i < len(rest):
            ch = rest[i]
            if ch == '"':
                try:
                    return json.loads('"' + ''.join(out) + '"')
                except Exception:
                    return ''.join(out)
            if ch == '\\':
                if i + 1 >= len(rest):
                    break
                out.append(ch)
                out.append(rest[i + 1])
                i += 2
                continue
            out.append(ch)
            i += 1
        partial = ''.join(out)
        try:
            return json.loads('"' + partial + '"')
        except Exception:
            if partial.endswith('\\'):
                partial = partial[:-1]
            try:
                return json.loads('"' + partial + '"')
            except Exception:
                return partial.replace('\\n', '\n').replace('\\t', '\t').replace('\\"', '"')

    def on_token(chunk: str) -> None:
        nonlocal stream_buf, printed_answer
        stream_buf += chunk
        current = _extract_partial_answer(stream_buf)
        if current and len(current) > len(printed_answer):
            delta = current[len(printed_answer):]
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed_answer = current

    with Status(status_message, stream=sys.stderr, enabled=status_enabled and not use_stream, clear=status_clear):
        with LlamaConnection(settings, model) as client:
            answer = generate_answer(
                client,
                mode,
                text,
                distro,
                failed_command=failed_command,
                max_tokens=settings.max_tokens,
                temperature=settings.temperature,
                stream=use_stream,
                on_token=on_token if use_stream else None,
            )
            # reflect actual reuse/cold start
            answer.reused_warm = getattr(client, "reused_warm", False)

    _debug(settings, f"references={list(answer.references)} attempts={answer.attempts} startup={answer.startup:.2f}s generation={answer.generation:.2f}s total={answer.elapsed:.2f}s reused_warm={answer.reused_warm}")
    _debug(settings, "timings=" + json.dumps(answer.timings, sort_keys=True, default=str))
    _debug(settings, f"risk model={answer.model_risk} final={answer.risk.label} blocked={answer.blocked!r} adjustment={answer.adjustment!r}")

    if settings.json_output:
        render_json(answer.to_dict())
        return 0

    if use_stream and printed_answer:
        sys.stdout.write("\n")
        sys.stdout.flush()
        if answer.command:
            render_command(answer.command, answer.risk, why=answer.why, blocked=answer.blocked, adjustment=answer.adjustment, color=color, out=sys.stdout)
    else:
        render_answer(answer, color=color, model_label=model.display_name)

    if not answer.command:
        return 0
    if answer.blocked:
        return 2

    interactive = interactive_output(sys.stdout)
    decision = confirm(answer.risk, interactive=interactive)
    if decision is None:
        render_hint(format_run_hint(answer.command), color=color)
        return 0
    if not decision:
        render_hint("Not executed.", color=color)
        render_hint(format_run_hint(answer.command), color=color)
        return 0
    return _execute_approved(answer.command, settings=settings)


def _cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    if settings.json_output:
        raise NinoError("`nino run` is interactive and cannot be combined with --json.\nUse `nino ask` or `nino fix` with --json to get a suggestion without running it.")

    parts = list(args.command or [])
    if parts:
        text = " ".join(parts).strip()
    elif not sys.stdin.isatty():
        text = sys.stdin.read().strip()
    else:
        text = ""
    if not text:
        raise NinoError('No command given. Example: nino run "pacman -Qs ssh"')

    command = clean_command(text).strip()
    blocked = block_reason(command, for_execution=True)
    risk = classify_risk(command)
    color = color_enabled(sys.stdout, no_color=settings.no_color)
    _debug(settings, f"run preview: risk={risk.label} blocked={blocked!r} command={command}")

    render_run_preview(command, risk, blocked=blocked, color=color)
    if blocked:
        return 2

    interactive = interactive_output(sys.stdout)
    if not interactive:
        render_hint("Not executed: approval needs an interactive terminal.", color=color)
        return 1

    decision = confirm(risk, interactive=True)
    if decision is None:
        render_hint("Not executed: could not read approval from the terminal.", color=color)
        return 1
    if not decision:
        render_hint("Not executed.", color=color)
        return 1
    return _execute_approved(command, settings=settings)


def _cmd_doctor(args: argparse.Namespace, settings: Settings) -> int:
    use_status = bool(args.test) and not settings.json_output and sys.stderr.isatty()
    color_err = color_enabled(sys.stderr, no_color=settings.no_color)
    with Status("Testing the local model (starts llama-server, then stops it)…", stream=sys.stderr, enabled=use_status, clear=use_status and color_err):
        report = collect_report(settings, test=bool(args.test))
    # Add warm server status (non-fatal)
    st = server_status()
    report["warm_server"] = st.to_dict()
    if settings.json_output:
        render_json(report)
    else:
        color = color_enabled(sys.stdout, no_color=settings.no_color)
        render_report(report, color=color)
        ws = report["warm_server"]
        label = "running" if ws.get("running") else "not running"
        print(f"Warm server  {label}" + (f" (pid {ws.get('pid')}, port {ws.get('port')})" if ws.get("running") else ""))
    return 0 if report.get("ok") else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.subcommand:
        parser.print_help()
        return 0

    json_mode = bool(getattr(args, "json_output", False))
    no_color = bool(getattr(args, "no_color", False))
    debug_mode = bool(getattr(args, "debug", False))
    try:
        settings = Settings.from_env(
            model=getattr(args, "model", None),
            server=getattr(args, "server", None),
            threads=getattr(args, "threads", None),
            ttl=getattr(args, "ttl", None),
            json_output=json_mode,
            debug=getattr(args, "debug", None),
            no_color=no_color,
        )
        if args.subcommand == "doctor":
            return _cmd_doctor(args, settings)
        if args.subcommand == "status":
            return _cmd_status(args, settings)
        if args.subcommand == "wake":
            return _cmd_wake(args, settings)
        if args.subcommand == "sleep":
            return _cmd_sleep(args, settings)
        if args.subcommand in {"run", "apply"}:
            return _cmd_run(args, settings)
        if args.subcommand in {"ask", "explain", "fix"}:
            return _cmd_suggest(args, settings)
        parser.print_help()
        return 2
    except NinoError as exc:
        return _report_error(exc, json_mode=json_mode, no_color=no_color, debug=debug_mode)
    except KeyboardInterrupt:
        sys.stderr.write("\nnino: interrupted.\n")
        return 130
    except BrokenPipeError:
        return 0
    except Exception as exc:
        if not debug_mode and not json_mode:
            sys.stderr.write(f"nino: unexpected error: {exc}\n")
            sys.stderr.write("Run again with --debug for details.\n")
            return 1
        return _report_error(exc, json_mode=json_mode, no_color=no_color, debug=True)
