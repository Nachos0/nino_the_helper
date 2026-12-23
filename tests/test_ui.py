"""Unit tests for terminal rendering, JSON output, and approval matching."""

from __future__ import annotations

import io
import json
import os
import unittest
from unittest import mock

from nino.distro import DistroInfo
from nino.engine import NinoAnswer
from nino.safety import Risk
from nino.ui import (
    Status,
    approval_matches,
    approval_prompt,
    color_enabled,
    confirm,
    format_run_hint,
    interactive_output,
    paint,
    render_answer,
    render_command,
    render_hint,
    render_run_preview,
    risk_style,
    wrap_text,
)
from nino.ui import render_json

CACHY = DistroInfo(
    id="cachyos",
    name="CachyOS Linux",
    pretty_name="CachyOS Linux",
    id_like=("arch",),
    family="arch",
    package_manager="pacman",
    aur_helpers=(),
    tools=("chwd",),
)


def make_answer(**overrides) -> NinoAnswer:
    values = dict(
        mode="ask",
        answer="Install it with pacman.",
        command="sudo pacman -S htop",
        risk=Risk.MODIFIES,
        why="Installs htop from the official repos.",
        distro=CACHY,
        model_path="/models/Qwen3.5-2B-Q4_K_M.gguf",
    )
    values.update(overrides)
    return NinoAnswer(**values)


class ColorTests(unittest.TestCase):
    def test_paint(self) -> None:
        self.assertEqual(paint("hi", "red", False), "hi")
        self.assertEqual(paint("hi", "red", True), "\x1b[31mhi\x1b[0m")
        self.assertEqual(paint("hi", "unknown", True), "hi")

    def test_color_enabled_requires_tty_and_respects_flags(self) -> None:
        self.assertFalse(color_enabled(io.StringIO(), no_color=False))
        self.assertFalse(color_enabled(io.StringIO(), no_color=True))

        class Tty(io.StringIO):
            def isatty(self) -> bool:
                return True

        with mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=True):
            self.assertTrue(color_enabled(Tty()))
            self.assertFalse(color_enabled(Tty(), no_color=True))
        with mock.patch.dict(os.environ, {"TERM": "xterm", "NO_COLOR": "1"}, clear=True):
            self.assertFalse(color_enabled(Tty()))
        with mock.patch.dict(os.environ, {"TERM": "dumb"}, clear=True):
            self.assertFalse(color_enabled(Tty()))

    def test_risk_style(self) -> None:
        self.assertEqual(risk_style(Risk.READ_ONLY), "green")
        self.assertEqual(risk_style(Risk.MODIFIES), "yellow")
        self.assertEqual(risk_style(Risk.DESTRUCTIVE), "red")


class ApprovalTests(unittest.TestCase):
    def test_prompts(self) -> None:
        self.assertIn("[y/N]", approval_prompt(Risk.READ_ONLY))
        self.assertIn("Type 'yes'", approval_prompt(Risk.MODIFIES))
        self.assertIn("destructive", approval_prompt(Risk.DESTRUCTIVE).lower())
        self.assertIn("Type 'yes'", approval_prompt(Risk.DESTRUCTIVE))

    def test_read_only_accepts_y_or_yes(self) -> None:
        for raw in ("y", "Y", "yes", "YES", " yes ", "Yes\n"):
            self.assertTrue(approval_matches(Risk.READ_ONLY, raw), raw)
        for raw in ("", None, "n", "no", "ye", "yep", "yes please", "\n"):
            self.assertFalse(approval_matches(Risk.READ_ONLY, raw), raw)

    def test_modifying_and_destructive_require_typed_yes(self) -> None:
        for risk in (Risk.MODIFIES, Risk.DESTRUCTIVE):
            with self.subTest(risk=risk):
                for raw in ("yes", "YES", " Yes ", "yes\n"):
                    self.assertTrue(approval_matches(risk, raw), raw)
                for raw in ("y", "Y", "ye", "yes!", "no", "", None, "do it"):
                    self.assertFalse(approval_matches(risk, raw), raw)

    def test_confirm_non_interactive_never_prompts(self) -> None:
        self.assertIsNone(confirm(Risk.READ_ONLY, interactive=False))
        self.assertIsNone(confirm(Risk.MODIFIES, interactive=False))
        self.assertIsNone(confirm(Risk.DESTRUCTIVE, interactive=False))

    def test_confirm_interactive_uses_prompt_line(self) -> None:
        with mock.patch("nino.ui.prompt_line", return_value="yes\n") as prompt:
            self.assertTrue(confirm(Risk.MODIFIES, interactive=True))
            prompt.assert_called_once()
            self.assertIn("Type 'yes'", prompt.call_args.args[0])
        with mock.patch("nino.ui.prompt_line", return_value="n\n"):
            self.assertFalse(confirm(Risk.READ_ONLY, interactive=True))
        with mock.patch("nino.ui.prompt_line", return_value=None):
            self.assertIsNone(confirm(Risk.READ_ONLY, interactive=True))
        with mock.patch("nino.ui.prompt_line", side_effect=KeyboardInterrupt):
            self.assertFalse(confirm(Risk.MODIFIES, interactive=True))

    def test_interactive_output_false_for_pipe(self) -> None:
        self.assertFalse(interactive_output(io.StringIO()))


class RenderingTests(unittest.TestCase):
    def test_format_run_hint_quotes_command(self) -> None:
        self.assertEqual(format_run_hint("echo hi"), "Run it with: nino run 'echo hi'")
        hint = format_run_hint("echo 'hi there'")
        self.assertTrue(hint.startswith("Run it with: nino run "))
        self.assertIn("hi there", hint)

    def test_render_answer_plain_text(self) -> None:
        out = io.StringIO()
        render_answer(make_answer(), color=False, out=out)
        text = out.getvalue()
        self.assertIn("Nino · CachyOS Linux (Arch) · Qwen3.5-2B-Q4_K_M.gguf", text)
        self.assertIn("Install it with pacman.", text)
        self.assertIn("$ sudo pacman -S htop", text)
        self.assertIn("Risk: modifies-system", text)
        self.assertIn("Installs htop from the official repos.", text)
        self.assertNotIn("\x1b[", text)

    def test_render_answer_with_color_and_adjustment(self) -> None:
        out = io.StringIO()
        answer = make_answer(adjustment="Added sudo for a command that needs root.")
        render_answer(answer, color=True, out=out)
        text = out.getvalue()
        self.assertIn("\x1b[", text)
        self.assertIn("Added sudo for a command that needs root.", text)

    def test_render_answer_without_command(self) -> None:
        out = io.StringIO()
        answer = make_answer(answer="Just an explanation.", command="", risk=Risk.READ_ONLY, why="")
        render_answer(answer, color=False, out=out)
        text = out.getvalue()
        self.assertIn("Just an explanation.", text)
        self.assertNotIn("Risk:", text)
        self.assertNotIn("$ ", text)

    def test_render_answer_blocked_and_custom_model_label(self) -> None:
        out = io.StringIO()
        answer = make_answer(
            command="rm -rf /",
            risk=Risk.DESTRUCTIVE,
            blocked="recursive delete of a critical path",
            why="Deletes everything.",
        )
        render_answer(answer, color=False, out=out, model_label="Qwen test model")
        text = out.getvalue()
        self.assertIn("Qwen test model", text)
        self.assertIn("Risk: destructive", text)
        self.assertIn("Blocked: recursive delete of a critical path", text)
        self.assertIn("Nino refuses to run this.", text)
        self.assertNotIn("— Deletes everything.", text)

    def test_render_answer_falls_back_for_missing_model_path(self) -> None:
        out = io.StringIO()
        render_answer(make_answer(model_path=""), color=False, out=out)
        self.assertIn("local model", out.getvalue())

    def test_render_command_wraps_long_commands(self) -> None:
        out = io.StringIO()
        long_command = "echo " + "a" * 200
        render_command(long_command, Risk.READ_ONLY, color=False, out=out)
        text = out.getvalue()
        self.assertIn("$ echo ", text)
        self.assertIn("Risk: read-only", text)

    def test_render_run_preview_blocked(self) -> None:
        out = io.StringIO()
        render_run_preview(
            "rm -rf /",
            Risk.DESTRUCTIVE,
            blocked="recursive delete of a critical path",
            color=False,
            out=out,
        )
        text = out.getvalue()
        self.assertIn("command preview", text)
        self.assertIn("$ rm -rf /", text)
        self.assertIn("Risk: destructive", text)
        self.assertIn("Blocked: recursive delete of a critical path", text)
        self.assertIn("Nino refuses to run this.", text)

    def test_render_hint_and_json(self) -> None:
        out = io.StringIO()
        render_hint("Not executed.", color=False, out=out)
        self.assertEqual(out.getvalue(), "  Not executed.\n")

        out = io.StringIO()
        render_json({"ok": True, "text": "héllo"}, out=out)
        self.assertEqual(json.loads(out.getvalue()), {"ok": True, "text": "héllo"})

    def test_wrap_text_keeps_paragraphs_and_indent(self) -> None:
        wrapped = wrap_text("one two three four five six seven eight", width=24, indent="> ")
        self.assertTrue(all(line.startswith("> ") for line in wrapped.splitlines()))
        self.assertGreater(len(wrapped.splitlines()), 1)
        two = wrap_text("first paragraph\n\nsecond paragraph", width=60)
        self.assertEqual(two, "first paragraph\n\nsecond paragraph")

    def test_status_enabled_writes_and_clears(self) -> None:
        out = io.StringIO()
        with Status("Working…", stream=out, enabled=True, clear=True):
            self.assertIn("Working…", out.getvalue())
        self.assertIn("\r\x1b[K", out.getvalue())

        out = io.StringIO()
        with Status("Working…", stream=out, enabled=True, clear=False):
            pass
        self.assertEqual(out.getvalue(), "Working…\n")

        out = io.StringIO()
        with Status("Hidden", stream=out, enabled=False, clear=True):
            pass
        self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
