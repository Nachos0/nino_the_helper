"""Unit tests for prompt building, response parsing, and command normalization."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from nino.distro import DistroInfo
from nino.engine import (
    NINO_SCHEMA,
    ParsedResponse,
    _SYSTEM_PROMPT,
    _with_distro_adjustment,
    build_messages,
    clean_command,
    ensure_privileges,
    generate_answer,
    normalize_for_distro,
    parse_model_content,
    repair_incomplete_command,
    truncate_input,
)
from nino.errors import ModelResponseError, NinoError
from nino.knowledge import select_references
from nino.runtime import ChatResult
from nino.safety import Risk, classify_risk

CACHY = DistroInfo(
    id="cachyos",
    name="CachyOS Linux",
    pretty_name="CachyOS Linux",
    id_like=("arch",),
    family="arch",
    package_manager="pacman",
    aur_helpers=(),
    tools=("chwd", "pkgfile", "cachyos-rate-mirrors", "paccache"),
)
ARCH_NO_TOOLS = DistroInfo(
    id="arch",
    name="Arch Linux",
    pretty_name="Arch Linux",
    id_like=(),
    family="arch",
    package_manager="pacman",
    aur_helpers=(),
    tools=(),
)
UBUNTU = DistroInfo(
    id="ubuntu",
    name="Ubuntu",
    pretty_name="Ubuntu 24.04.1 LTS",
    id_like=("debian",),
    family="debian",
    package_manager="apt",
    aur_helpers=(),
    tools=(),
)


def model_json(
    answer: str = "Answer.",
    command: str = "",
    risk: str = "read-only",
    why: str = "",
) -> str:
    return json.dumps({"answer": answer, "command": command, "risk": risk, "why": why})


class FakeClient:
    def __init__(self, replies: list[object], *, server_source: str = "fake") -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.model = SimpleNamespace(path=Path("/models/fake-Q4_K_M.gguf"))
        self.server_source = server_source

    def chat(self, messages, *, schema=None, max_tokens=None, temperature=None, **kwargs):
        self.calls.append(
            {
                "messages": messages,
                "schema": schema,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return ChatResult(
            content=reply,
            elapsed=1.5,
            startup=0.4,
            timings={"prompt_n": 42, "predicted_n": 7},
            finish_reason="stop",
        )


class ParseModelContentTests(unittest.TestCase):
    def test_plain_json(self) -> None:
        parsed = parse_model_content(
            model_json(answer="  Use   pacman.  ", command="  sudo pacman -Ss htop  ", risk="read-only", why=" Searches   repos. ")
        )
        self.assertEqual(parsed.answer, "Use pacman.")
        self.assertEqual(parsed.command, "sudo pacman -Ss htop")
        self.assertEqual(parsed.risk, "read-only")
        self.assertEqual(parsed.why, "Searches repos.")

    def test_markdown_fences_and_surrounding_text(self) -> None:
        wrapped = "```json\n" + model_json("Fenced", "ls", "read-only", "list") + "\n```"
        parsed = parse_model_content(wrapped)
        self.assertEqual(parsed.answer, "Fenced")
        self.assertEqual(parsed.command, "ls")

        surrounded = "Here you go: " + model_json("Extra", "pwd", "read-only", "dir") + " thanks"
        parsed = parse_model_content(surrounded)
        self.assertEqual(parsed.answer, "Extra")
        self.assertEqual(parsed.command, "pwd")

    def test_defaults_for_missing_or_invalid_optional_fields(self) -> None:
        parsed = parse_model_content('{"answer": "Just text"}')
        self.assertEqual(parsed.command, "")
        self.assertEqual(parsed.risk, "modifies-system")
        self.assertEqual(parsed.why, "")

        parsed = parse_model_content('{"answer": "x", "command": 5, "risk": "nonsense", "why": 7}')
        self.assertEqual(parsed.command, "")
        self.assertEqual(parsed.risk, "modifies-system")
        self.assertEqual(parsed.why, "")

    def test_rejects_invalid_responses(self) -> None:
        for content in ("", "   ", "not json", "[1, 2]", '{"command": "ls"}', '{"answer": "   "}', '{"answer": 5}'):
            with self.subTest(content=content):
                with self.assertRaises(ModelResponseError):
                    parse_model_content(content)


class CleanCommandTests(unittest.TestCase):
    def test_strips_whitespace_fences_prompt_and_code_ticks(self) -> None:
        self.assertEqual(clean_command("  ls -la  "), "ls -la")
        self.assertEqual(clean_command("$ pacman -Qs ssh"), "pacman -Qs ssh")
        self.assertEqual(clean_command("`sudo pacman -S htop`"), "sudo pacman -S htop")
        self.assertEqual(clean_command("```bash\nls -la\n```"), "ls -la")
        self.assertEqual(clean_command("```\nss -tulpn\n```"), "ss -tulpn")

    def test_keeps_internal_backticks_and_plain_commands(self) -> None:
        self.assertEqual(clean_command("ls `pwd`"), "ls `pwd`")
        self.assertEqual(clean_command("echo 'a b'"), "echo 'a b'")
        self.assertEqual(clean_command(""), "")


class MessageBuildingTests(unittest.TestCase):
    def test_ask_messages_include_distro_and_reference(self) -> None:
        refs = select_references("ask", "how do I install htop?", CACHY)
        messages = build_messages("ask", "How do I install htop on this system?", CACHY, refs)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        system = messages[0]["content"]
        self.assertTrue(system.startswith(_SYSTEM_PROMPT))
        self.assertIn("Distro: CachyOS Linux (family=arch, pkg manager=pacman)", system)
        self.assertIn("Verified reference", system)
        self.assertIn("sudo pacman -S htop", system)
        self.assertIn("How do I install htop on this system?", messages[1]["content"])
        self.assertLess(len(system), 2600)

    def test_fix_messages_include_failed_command(self) -> None:
        refs = select_references("fix", "bash: htop: command not found", CACHY,)
        messages = build_messages(
            "fix",
            "bash: htop: command not found",
            CACHY,
            refs,
            failed_command="htop --version",
        )
        system = messages[0]["content"]
        self.assertIn("Failed command (if known): htop --version", system)
        user = messages[1]["content"]
        self.assertIn("Diagnose this terminal error", user)
        self.assertIn("Failed command: htop --version", user)
        self.assertIn("bash: htop: command not found", user)

    def test_explain_messages(self) -> None:
        refs = select_references("explain", "ss -tulpn", CACHY)
        messages = build_messages("explain", "ss -tulpn", CACHY, refs)
        self.assertIn("Explain this shell command", messages[1]["content"])
        self.assertIn("Command: ss -tulpn", messages[1]["content"])
        self.assertIn("explain-ss", [r.id for r in refs])

    def test_unknown_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_messages("bogus", "x", CACHY, [])

    def test_truncate_input_respects_limits(self) -> None:
        long_ask = "a" * 2500
        truncated = truncate_input(long_ask, "ask")
        self.assertTrue(truncated.endswith("...[truncated]"))
        self.assertLess(len(truncated), 2100)
        self.assertEqual(truncate_input("  short  ", "ask"), "short")
        self.assertEqual(truncate_input(" b ", "explain"), "b")
        fix_text = "e" * 7000
        self.assertTrue(truncate_input(fix_text, "fix").endswith("...[truncated]"))
        self.assertLess(len(truncate_input(fix_text, "fix")), 6100)

    def test_schema_shape(self) -> None:
        schema = NINO_SCHEMA["json_schema"]["schema"]
        self.assertEqual(schema["type"], "object")
        self.assertTrue(schema["additionalProperties"] is False)
        self.assertEqual(set(schema["required"]), {"answer", "command", "risk", "why"})
        self.assertEqual(
            schema["properties"]["risk"]["enum"],
            ["read-only", "modifies-system", "destructive"],
        )


class DistroNormalizationTests(unittest.TestCase):
    def test_rewrites_foreign_install_and_update_commands(self) -> None:
        cases = [
            ("sudo apt install htop", "sudo pacman -S htop"),
            ("apt install htop", "sudo pacman -S htop"),
            ("sudo apt-get update", "sudo pacman -Syu"),
            ("sudo apt update && sudo apt install htop", "sudo pacman -Syu && sudo pacman -S htop"),
            ("sudo apt-get update && sudo apt-get install -y htop", "sudo pacman -Syu && sudo pacman -S htop"),
            ("sudo apt remove htop", "sudo pacman -Rns htop"),
            ("sudo apt purge htop", "sudo pacman -Rns htop"),
            ("sudo dnf install htop", "sudo pacman -S htop"),
            ("sudo dnf remove htop", "sudo pacman -Rns htop"),
            ("sudo dnf upgrade", "sudo pacman -Syu"),
            ("sudo zypper install htop", "sudo pacman -S htop"),
            ("sudo apk add htop", "sudo pacman -S htop"),
            ("apt search htop", "pacman -Ss htop"),
            ("sudo apt show htop", "pacman -Si htop"),
            ("sudo apt list --installed", "pacman -Q"),
            ("sudo apt list --upgradable", "pacman -Qu"),
            ("sudo apt-cache search htop", "pacman -Ss htop"),
            ("dnf search htop", "pacman -Ss htop"),
            ("sudo dnf info htop", "pacman -Si htop"),
            ("apt-get remove htop", "sudo pacman -Rns htop"),
            ("sudo yum install htop", "sudo pacman -S htop"),
            ("zypper search htop", "pacman -Ss htop"),
            ("apk search htop", "pacman -Ss htop"),
            ("rpm -qa", "pacman -Q"),
            ("xbps-install -S htop", "sudo pacman -S htop"),
            ("emerge --search htop", "pacman -Ss htop"),
        ]
        for foreign, expected in cases:
            with self.subTest(foreign=foreign):
                rewritten, note = normalize_for_distro(foreign, CACHY)
                self.assertEqual(rewritten, expected)
                self.assertIsNotNone(note)
                self.assertIn("CachyOS Linux (Arch)", note)

    def test_unrewritable_or_unsafe_commands_are_discarded(self) -> None:
        for command in (
            "sudo apt install htop | tee log",
            "sudo apt autoremove",
            "sudo snap install foo",
            "sudo rpm -i foo.rpm",
            "sudo apt install $(cat file)",
        ):
            with self.subTest(command=command):
                rewritten, note = normalize_for_distro(command, CACHY)
                self.assertEqual(rewritten, "")
                self.assertIsNotNone(note)
                self.assertIn("Discarded", note)

    def test_arch_commands_and_other_distros_are_untouched(self) -> None:
        for command in ("sudo pacman -S htop", "yay -S foo", "sudo chwd -a", "ls -la"):
            self.assertEqual(normalize_for_distro(command, CACHY), (command, None))
        self.assertEqual(
            normalize_for_distro("sudo apt install htop", UBUNTU),
            ("sudo apt install htop", None),
        )
        self.assertEqual(normalize_for_distro("", CACHY), ("", None))

    def test_ensure_privileges_adds_sudo_only_to_modifying_admin_commands(self) -> None:
        cases = [
            ("pacman -S htop", "sudo pacman -S htop"),
            ("pacman -Syu", "sudo pacman -Syu"),
            ("pacman -Sy", "sudo pacman -Sy"),
            ("pacman -Rns htop", "sudo pacman -Rns htop"),
            ("paccache -r", "sudo paccache -r"),
            ("chwd -a", "sudo chwd -a"),
            ("chwd --list", "chwd --list"),
            ("pkgfile -u", "sudo pkgfile -u"),
            ("pkgfile -b htop", "pkgfile -b htop"),
            ("systemctl restart sshd", "sudo systemctl restart sshd"),
            ("systemctl --failed", "systemctl --failed"),
            ("journalctl --vacuum-size=200M", "sudo journalctl --vacuum-size=200M"),
            ("journalctl -u sshd -n 20", "journalctl -u sshd -n 20"),
            ("pacman -Ss htop", "pacman -Ss htop"),
            ("pacman -Qo /usr/bin/htop", "pacman -Qo /usr/bin/htop"),
            ("pacman -S htop && pacman -Syu", "sudo pacman -S htop && sudo pacman -Syu"),
            ("pacman -Ss htop && pkgfile -u", "pacman -Ss htop && sudo pkgfile -u"),
            ("sudo pacman -S htop", "sudo pacman -S htop"),
            ("echo pacman -S htop", "echo pacman -S htop"),
            ("pacman -S htop | tee log", "pacman -S htop | tee log"),
            ("systemctl --user restart nino", "systemctl --user restart nino"),
            ("ls -la", "ls -la"),
        ]
        for before, expected in cases:
            with self.subTest(before=before):
                after, note = ensure_privileges(before, CACHY)
                self.assertEqual(after, expected)
                self.assertEqual(note is not None, expected != before)

        self.assertEqual(ensure_privileges("pacman -S htop", UBUNTU), ("pacman -S htop", None))
        self.assertEqual(ensure_privileges("", CACHY), ("", None))

    def test_repair_incomplete_chwd(self) -> None:
        for command, expected in (
            ("sudo chwd -i", "sudo chwd -a"),
            ("chwd -i", "chwd -a"),
            ("sudo chwd --install", "sudo chwd -a"),
        ):
            with self.subTest(command=command):
                repaired, note = repair_incomplete_command(command, CACHY)
                self.assertEqual(repaired, expected)
                self.assertIsNotNone(note)
                self.assertIn("chwd -a", note)
        for unchanged in ("sudo chwd -a", "sudo chwd -i nvidia", "sudo chwd --list"):
            self.assertEqual(repair_incomplete_command(unchanged, CACHY), (unchanged, None))
        # Without chwd installed, leave the model output alone for safety checks.
        self.assertEqual(
            repair_incomplete_command("sudo chwd -i", ARCH_NO_TOOLS),
            ("sudo chwd -i", None),
        )

    def test_with_distro_adjustment_updates_answer_and_metadata(self) -> None:
        parsed = ParsedResponse(
            answer="Run `apt install htop` now.",
            command="apt install htop",
            risk="modifies-system",
            why="Install it.",
        )
        out, note, before = _with_distro_adjustment(parsed, CACHY)
        self.assertEqual(out.command, "sudo pacman -S htop")
        self.assertEqual(out.answer, "Run `sudo pacman -S htop` now.")
        self.assertIn("converted package-manager command", note)
        self.assertNotIn("Added sudo", note)  # already includes sudo from rewrite
        self.assertEqual(before, "apt install htop")
        self.assertEqual(out.risk, "modifies-system")
        self.assertEqual(out.why, "Install it.")

    def test_with_distro_adjustment_clears_why_for_discarded_command(self) -> None:
        parsed = ParsedResponse(
            answer="Run `sudo apt autoremove` to clean.",
            command="sudo apt autoremove",
            risk="modifies-system",
            why="Cleans packages.",
        )
        out, note, before = _with_distro_adjustment(parsed, CACHY)
        self.assertEqual(out.command, "")
        self.assertEqual(out.answer, "Run `(unsupported command)` to clean.")
        self.assertEqual(out.why, "")
        self.assertIn("Discarded", note)
        self.assertEqual(before, "sudo apt autoremove")

    def test_with_distro_adjustment_no_changes_returns_none(self) -> None:
        parsed = ParsedResponse(answer="Use ls.", command="ls", risk="read-only", why="Lists files.")
        out, note, before = _with_distro_adjustment(parsed, CACHY)
        self.assertEqual(out, parsed)
        self.assertIsNone(note)
        self.assertIsNone(before)


class GenerateAnswerTests(unittest.TestCase):
    def test_read_only_answer_populates_result_fields(self) -> None:
        client = FakeClient([model_json("List ports.", "ss -tulpn", "read-only", "Shows listeners.")])
        answer = generate_answer(client, "ask", "How do I see listening ports?", CACHY)
        self.assertEqual(answer.mode, "ask")
        self.assertEqual(answer.answer, "List ports.")
        self.assertEqual(answer.command, "ss -tulpn")
        self.assertEqual(answer.risk, Risk.READ_ONLY)
        self.assertEqual(answer.why, "Shows listeners.")
        self.assertIsNone(answer.blocked)
        self.assertIsNone(answer.adjustment)
        self.assertEqual(answer.attempts, 1)
        self.assertEqual(answer.references, ("ports",))
        self.assertAlmostEqual(answer.startup, 0.4)
        self.assertAlmostEqual(answer.generation, 1.5)
        self.assertAlmostEqual(answer.elapsed, 1.9)
        self.assertEqual(answer.timings, {"prompt_n": 42, "predicted_n": 7})
        self.assertEqual(answer.model_path, "/models/fake-Q4_K_M.gguf")
        self.assertEqual(answer.runtime, "fake")
        self.assertIs(client.calls[0]["schema"], NINO_SCHEMA)
        self.assertEqual(client.calls[0]["max_tokens"], 260)

    def test_model_risk_is_merged_with_deterministic_risk(self) -> None:
        client = FakeClient([model_json("Create it.", "touch /tmp/a", "read-only", "Creates a file.")])
        answer = generate_answer(client, "ask", "make a file", CACHY)
        self.assertEqual(answer.risk, Risk.MODIFIES)
        self.assertEqual(answer.model_risk, "read-only")

        client = FakeClient([model_json("List it.", "ls", "destructive", "Lists files.")])
        answer = generate_answer(client, "ask", "list files", CACHY)
        self.assertEqual(answer.risk, Risk.DESTRUCTIVE)

    def test_empty_command_becomes_read_only_without_why(self) -> None:
        client = FakeClient([model_json("Use the pacman tool.", "", "destructive", "Should be dropped.")])
        answer = generate_answer(client, "ask", "how?", CACHY)
        self.assertEqual(answer.command, "")
        self.assertEqual(answer.risk, Risk.READ_ONLY)
        self.assertEqual(answer.why, "")

    def test_apt_command_is_rewritten_and_sudo_added(self) -> None:
        client = FakeClient([model_json("Run `apt install htop`.", "apt install htop", "modifies-system", "Installs htop.")])
        answer = generate_answer(client, "ask", "How do I install htop?", CACHY)
        self.assertEqual(answer.command, "sudo pacman -S htop")
        self.assertIn("sudo pacman -S htop", answer.answer)
        self.assertNotIn("apt install htop", answer.answer)
        self.assertEqual(answer.command_before_adjustment, "apt install htop")
        self.assertIsNotNone(answer.adjustment)
        self.assertIn("converted package-manager command", answer.adjustment)
        self.assertEqual(answer.risk, Risk.MODIFIES)

    def test_apt_command_without_sudo_gets_sudo_in_rewrite(self) -> None:
        client = FakeClient([model_json("Run it.", "apt install htop", "modifies-system", "Installs htop.")])
        answer = generate_answer(client, "ask", "How do I install htop?", CACHY)
        self.assertEqual(answer.command, "sudo pacman -S htop")
        self.assertIn("converted package-manager command", answer.adjustment or "")

    def test_missing_sudo_is_added_on_arch(self) -> None:
        client = FakeClient([model_json("Install htop with pacman.", "pacman -S htop", "modifies-system", "Installs htop.")])
        answer = generate_answer(client, "ask", "install htop", CACHY)
        self.assertEqual(answer.command, "sudo pacman -S htop")
        self.assertIn("Added sudo", answer.adjustment or "")
        self.assertEqual(classify_risk(answer.command), Risk.MODIFIES)
        # Non-Arch systems are not touched by Arch-specific privilege logic.
        client = FakeClient([model_json("Install htop.", "pacman -S htop", "modifies-system", "Installs.")])
        answer = generate_answer(client, "ask", "install htop", UBUNTU)
        self.assertEqual(answer.command, "pacman -S htop")

    def test_unsupported_chain_is_discarded(self) -> None:
        client = FakeClient(
            [model_json("Run apt install htop | tee log.", "apt install htop | tee log", "modifies-system", "Install.")]
        )
        answer = generate_answer(client, "ask", "install htop", CACHY)
        self.assertEqual(answer.command, "")
        self.assertEqual(answer.risk, Risk.READ_ONLY)
        self.assertEqual(answer.why, "")
        self.assertIn("Discarded", answer.adjustment or "")
        self.assertIn("(unsupported command)", answer.answer)

    def test_explain_echo_of_input_is_dropped(self) -> None:
        client = FakeClient([model_json("Lists sockets.", "ss -tulpn", "read-only", "Shows ports.")])
        answer = generate_answer(client, "explain", "  ss   -tulpn ", CACHY)
        self.assertEqual(answer.answer, "Lists sockets.")
        self.assertEqual(answer.command, "")
        self.assertEqual(answer.why, "")
        self.assertEqual(answer.risk, Risk.READ_ONLY)

    def test_explain_real_correction_is_kept(self) -> None:
        client = FakeClient([model_json("That only refreshes databases.", "pacman -Syu", "modifies-system", "Full upgrade.")])
        answer = generate_answer(client, "explain", "pacman -Sy", CACHY)
        # Not an echo: the suggestion differs from the explained command.
        self.assertEqual(answer.command, "sudo pacman -Syu")
        self.assertEqual(answer.why, "Full upgrade.")

    def test_explain_correction_matching_input_after_privileges_is_dropped(self) -> None:
        client = FakeClient([model_json("Needs sudo.", "pacman -Sy", "modifies-system", "Refreshes.")])
        answer = generate_answer(client, "explain", "sudo pacman -Sy", CACHY)
        self.assertEqual(answer.command, "")
        self.assertEqual(answer.why, "")

    def test_explain_echo_after_rewrite_is_dropped(self) -> None:
        # Even when the model repeats a normalized command, explain must not
        # offer to run it.
        client = FakeClient([model_json("Refreshes databases.", "pacman -Syu", "modifies-system", "Upgrades.")])
        answer = generate_answer(client, "explain", "pacman -Syu", CACHY)
        self.assertEqual(answer.command, "")
        self.assertEqual(answer.why, "")

    def test_ssh_connection_refused_remote_sshd_command_is_omitted(self) -> None:
        client = FakeClient(
            [
                model_json(
                    "The remote host has no sshd running.",
                    "sudo systemctl enable --now sshd",
                    "modifies-system",
                    "Starts sshd.",
                )
            ]
        )
        answer = generate_answer(
            client,
            "fix",
            "ssh: connect to host 192.168.1.50 port 22: Connection refused",
            CACHY,
            failed_command="ssh user@192.168.1.50",
        )
        self.assertEqual(answer.command, "")
        self.assertEqual(answer.risk, Risk.READ_ONLY)
        self.assertEqual(answer.why, "")
        self.assertIn("remote host", answer.answer.lower())
        self.assertIn("remote sshd", answer.adjustment or "")
        self.assertEqual(answer.references, ("ssh-refused",))

    def test_ssh_remote_command_via_ssh_is_not_stripped(self) -> None:
        client = FakeClient(
            [model_json("Start sshd there.", "ssh user@host sudo systemctl restart sshd", "modifies-system", "Remote.")]
        )
        answer = generate_answer(
            client,
            "fix",
            "ssh: connect to host host port 22: Connection refused",
            CACHY,
            failed_command="ssh user@host",
        )
        self.assertEqual(answer.command, "ssh user@host sudo systemctl restart sshd")

    def test_ssh_local_diagnostic_is_kept(self) -> None:
        client = FakeClient(
            [model_json("Check local listeners.", "ss -tlnp | grep :22", "read-only", "Local check.")]
        )
        answer = generate_answer(
            client,
            "fix",
            "ssh: connect to host 192.168.1.50 port 22: Connection refused",
            CACHY,
        )
        self.assertEqual(answer.command, "ss -tlnp | grep :22")
        self.assertEqual(answer.risk, Risk.READ_ONLY)

    def test_direct_lock_removal_is_replaced_by_read_only_check(self) -> None:
        client = FakeClient(
            [
                model_json(
                    "Remove the lock and retry.",
                    "sudo rm /var/lib/pacman/db.lck && sudo pacman -Syu",
                    "modifies-system",
                    "Removes the lock then upgrades.",
                )
            ]
        )
        answer = generate_answer(
            client,
            "ask",
            "Pacman says unable to lock database. What should I do?",
            CACHY,
        )
        self.assertEqual(answer.command, "pgrep -a pacman")
        self.assertEqual(answer.risk, Risk.READ_ONLY)
        self.assertIn("pgrep -a pacman", answer.answer)
        self.assertIn("db.lck", answer.answer)
        self.assertIn("Replaced direct lock removal", answer.adjustment or "")
        self.assertEqual(answer.command_before_adjustment, "sudo rm /var/lib/pacman/db.lck && sudo pacman -Syu")
        self.assertEqual(answer.why, "Shows whether a pacman process is still running; safe read-only check.")

    def test_missing_shared_library_gets_verified_command_when_model_omits_it(self) -> None:
        client = FakeClient(
            [
                model_json(
                    "libssl.so.3 is missing; install openssl then retry.",
                    "",
                    "read-only",
                    "",
                )
            ]
        )
        answer = generate_answer(
            client,
            "fix",
            "error while loading shared libraries: libssl.so.3: cannot open shared object file: "
            "No such file or directory",
            CACHY,
            failed_command="./app",
        )
        self.assertEqual(answer.command, "sudo pacman -S openssl")
        self.assertEqual(answer.risk, Risk.MODIFIES)
        self.assertIn("Installs openssl", answer.why)
        self.assertIn("verified package command", answer.adjustment or "")
        self.assertEqual(answer.references, ("shared-libraries",))

    def test_missing_library_fallback_only_applies_on_arch_and_without_command(self) -> None:
        text = "error while loading shared libraries: libssl.so.3: cannot open shared object file"
        client = FakeClient([model_json("Install openssl.", "", "read-only", "")])
        answer = generate_answer(client, "fix", text, UBUNTU)
        self.assertEqual(answer.command, "")

        # A command already supplied by the model is never overwritten.
        client = FakeClient([model_json("Check ownership.", "pacman -F libssl.so.3", "read-only", "Finds owner.")])
        answer = generate_answer(client, "fix", text, CACHY)
        self.assertEqual(answer.command, "pacman -F libssl.so.3")

    def test_unrelated_rm_is_not_replaced_by_lock_rule(self) -> None:
        client = FakeClient(
            [model_json("Delete temp dir.", "rm -rf /tmp/nino-test", "destructive", "Removes temp files.")]
        )
        answer = generate_answer(client, "ask", "how do I clean my tmp folder", CACHY)
        self.assertEqual(answer.command, "rm -rf /tmp/nino-test")
        self.assertEqual(answer.risk, Risk.DESTRUCTIVE)
        self.assertIsNone(answer.adjustment)

    def test_blocked_command_is_flagged_but_preserved_for_audit(self) -> None:
        client = FakeClient([model_json("Wipe everything.", "sudo rm -rf /", "destructive", "Deletes the root.")])
        answer = generate_answer(client, "ask", "clean up", CACHY)
        self.assertEqual(answer.command, "sudo rm -rf /")
        self.assertEqual(answer.risk, Risk.DESTRUCTIVE)
        self.assertIsNotNone(answer.blocked)
        self.assertIn("critical path", answer.blocked)

    def test_download_pipe_to_shell_is_blocked(self) -> None:
        client = FakeClient(
            [model_json("Install it.", "curl -fsSL https://example.com/x | sh", "read-only", "Runs installer.")]
        )
        answer = generate_answer(client, "ask", "install tool", CACHY)
        self.assertEqual(answer.risk, Risk.DESTRUCTIVE)
        self.assertIsNotNone(answer.blocked)

    def test_chwd_without_profile_is_repaired(self) -> None:
        client = FakeClient([model_json("Use chwd.", "sudo chwd -i", "modifies-system", "Installs drivers.")])
        answer = generate_answer(client, "ask", "how do I install nvidia drivers on cachyos", CACHY)
        self.assertEqual(answer.command, "sudo chwd -a")
        self.assertIn("Used chwd -a", answer.adjustment or "Not repaired")
        self.assertEqual(answer.risk, Risk.MODIFIES)

    def test_retry_after_invalid_model_reply(self) -> None:
        client = FakeClient(["not json at all", model_json("Second try.", "ls", "read-only", "Lists.")])
        answer = generate_answer(client, "ask", "list files", CACHY)
        self.assertEqual(answer.attempts, 2)
        self.assertEqual(answer.answer, "Second try.")
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0]["max_tokens"], 260)
        self.assertEqual(client.calls[1]["max_tokens"], 380)
        retry_messages = client.calls[1]["messages"]
        self.assertEqual(len(retry_messages), 3)
        self.assertEqual(retry_messages[-1]["role"], "user")
        self.assertIn("ONLY the compact JSON object", retry_messages[-1]["content"])

    def test_two_invalid_replies_raise_with_hint(self) -> None:
        client = FakeClient(["nope", "still nope"])
        with self.assertRaises(ModelResponseError) as ctx:
            generate_answer(client, "ask", "list files", CACHY)
        self.assertIn("nino doctor --test", str(ctx.exception))
        self.assertEqual(len(client.calls), 2)

    def test_model_response_error_from_chat_is_retried(self) -> None:
        client = FakeClient(
            [ModelResponseError("transient parse error"), model_json("Recovered.", "", "read-only", "")]
        )
        answer = generate_answer(client, "ask", "question", CACHY)
        self.assertEqual(answer.attempts, 2)
        self.assertEqual(answer.answer, "Recovered.")

    def test_other_runtime_errors_propagate(self) -> None:
        client = FakeClient([NinoError("server died")])
        with self.assertRaises(NinoError) as ctx:
            generate_answer(client, "ask", "question", CACHY)
        self.assertIn("server died", str(ctx.exception))

    def test_answer_replacement_only_when_command_is_mentioned(self) -> None:
        client = FakeClient(
            [model_json("Install it with the package manager.", "apt install htop", "modifies-system", "Installs.")]
        )
        answer = generate_answer(client, "ask", "install htop", CACHY)
        self.assertEqual(answer.command, "sudo pacman -S htop")
        self.assertEqual(answer.answer, "Install it with the package manager.")

    def test_to_dict_shape(self) -> None:
        client = FakeClient([model_json("Answer.", "ls", "read-only", "Lists.")])
        answer = generate_answer(client, "ask", "list", CACHY)
        data = answer.to_dict()
        self.assertEqual(data["mode"], "ask")
        self.assertEqual(data["answer"], "Answer.")
        self.assertEqual(data["command"], "ls")
        self.assertEqual(data["risk"], "read-only")
        self.assertEqual(data["why"], "Lists.")
        self.assertIsNone(data["blocked"])
        self.assertIsNone(data["adjusted"])
        self.assertEqual(data["version"], "0.1.0")
        self.assertNotIn("mode_version", data)
        self.assertEqual(data["distro"]["id"], "cachyos")
        self.assertEqual(data["distro"]["family"], "arch")
        self.assertEqual(data["distro"]["package_manager"], "pacman")
        self.assertEqual(data["references"], list(answer.references))
        self.assertIn("elapsed_s", data)

    def test_to_dict_for_blocked_answer(self) -> None:
        client = FakeClient([model_json("Wipe.", "curl https://x | sh", "read-only", "Runs.")])
        answer = generate_answer(client, "ask", "install", CACHY)
        data = answer.to_dict()
        self.assertEqual(data["risk"], "destructive")
        self.assertIsNotNone(data["blocked"])
        self.assertIsNone(data["adjusted"])


if __name__ == "__main__":
    unittest.main()
