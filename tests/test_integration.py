"""Live integration tests: real local Qwen3.5-2B model through the CLI.

These run actual on-demand llama-server requests and are skipped when the
model or bundled runtime is not present. They verify each model-backed CLI
command plus cleanup of the temporary server process.
"""

from __future__ import annotations

import json
import unittest

from helpers import (
    BIN,
    kill_pids,
    llama_server_pids,
    live_model_available,
    run_cli,
)
from nino.safety import Risk, classify_risk

FOREIGN_MANAGERS = ("apt ", "apt-get", "dpkg", "dnf ", "yum ", "zypper", "rpm ", "snap ")


@unittest.skipUnless(live_model_available(), "real local model or bundled llama.cpp runtime missing")
class LiveModelCliTests(unittest.TestCase):
    maxDiff = 4000

    def live(self, args: list[str], **kwargs):
        """Run the CLI without an external endpoint and fail on leaked servers."""
        before = llama_server_pids()
        try:
            result = run_cli(args, env={"NINO_THREADS": "4"}, **kwargs)
        except BaseException:
            leaked = llama_server_pids() - before
            if leaked:
                kill_pids(leaked)
            raise
        leaked = llama_server_pids() - before
        if leaked:
            kill_pids(leaked)
            self.fail(f"llama-server process(es) left running after CLI exit: {sorted(leaked)}")
        return result

    def assert_no_foreign_manager(self, command: str) -> None:
        lowered = f" {command.lower()}"
        for foreign in FOREIGN_MANAGERS:
            self.assertNotIn(foreign, lowered, f"foreign package manager in command: {command!r}")

    def test_doctor_test_with_real_model(self) -> None:
        result = self.live(["--json", "doctor", "--test"], timeout=240)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["ok"], payload)
        self.assertTrue(payload["model"]["ok"])
        self.assertEqual(payload["model"]["quant"], "Q4_K_M")
        self.assertEqual(payload["model"]["architecture"], "qwen35")
        self.assertTrue(payload["runtime"]["ok"])
        self.assertEqual(payload["runtime"]["mode"], "managed")
        self.assertTrue(payload["test"]["ok"], payload["test"])
        self.assertTrue(str(payload["test"]["reply"]).strip())
        self.assertGreater(payload["test"]["startup_s"], 0)
        self.assertGreater(payload["test"]["generation_s"], 0)
        self.assertIsNone(result.stderr.strip() or None)

    def test_ask_json_with_real_model(self) -> None:
        result = self.live(
            ["--json", "--no-color", "ask", "How do I install htop on this system?"],
            timeout=240,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "ask")
        self.assertEqual(payload["version"], "0.1.0")
        self.assertTrue(payload["answer"].strip())
        self.assertIn("pacman-basics", payload["references"])
        self.assertEqual(payload["distro"]["family"], "arch")
        self.assertEqual(payload["distro"]["package_manager"], "pacman")
        command = payload["command"]
        self.assertTrue(command, f"model gave no command: {payload}")
        self.assertIn("pacman", command.lower(), payload)
        self.assertIn("htop", command.lower(), payload)
        if "pacman -s" in command.lower():
            self.assertTrue(command.startswith("sudo pacman -S"), payload)
        self.assert_no_foreign_manager(command)
        self.assertNotIn("cachyos-aur", command.lower())
        self.assertIsNone(payload["blocked"])
        self.assertGreaterEqual(Risk.parse(payload["risk"]), classify_risk(command))

    def test_explain_json_with_real_model(self) -> None:
        result = self.live(["--json", "--no-color", "explain", "ss -tulpn"], timeout=240)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "explain")
        self.assertIn("explain-ss", payload["references"])
        answer = payload["answer"].lower()
        self.assertTrue(
            any(word in answer for word in ("port", "socket", "listen", "tcp", "udp")),
            payload["answer"],
        )
        # Explaining a command must not offer to run the same command again.
        self.assertNotEqual(payload["command"], "ss -tulpn")
        self.assertEqual(payload["command"], "")
        self.assertEqual(payload["why"], "")
        self.assertEqual(payload["risk"], "read-only")

    def test_fix_json_from_pipe_with_real_model(self) -> None:
        error_text = (
            "error while loading shared libraries: libssl.so.3: cannot open shared object file: "
            "No such file or directory\n"
        )
        result = self.live(
            ["--json", "--no-color", "fix", "--command", "./app"],
            input_text=error_text,
            timeout=240,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "fix")
        self.assertIn("shared-libraries", payload["references"])
        combined = (payload["answer"] + " " + payload["command"]).lower()
        self.assertTrue("openssl" in combined or "libssl" in combined, payload)
        command = payload["command"]
        self.assertTrue(command, payload)
        self.assertIn("pacman", command.lower(), payload)
        if "pacman -s" in command.lower():
            self.assertTrue(command.startswith("sudo pacman -S"), payload)
        self.assert_no_foreign_manager(command)
        self.assertIsNone(payload["blocked"])

    def test_fix_ssh_refused_does_not_offer_local_sshd_start(self) -> None:
        result = self.live(
            [
                "--json",
                "--no-color",
                "fix",
                "--command",
                "ssh user@192.168.1.50",
            ],
            input_text="ssh: connect to host 192.168.1.50 port 22: Connection refused\n",
            timeout=240,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "fix")
        self.assertIn("ssh-refused", payload["references"])
        command = payload["command"]
        # A remote-host sshd fix must never be offered as a local command.
        if "systemctl" in command.lower():
            self.assertTrue(command.lstrip().startswith("ssh "), payload)
        self.assertTrue(payload["answer"].strip())
        combined = (payload["answer"] + " " + command).lower()
        self.assertTrue(
            any(word in combined for word in ("remote", "remote host", "target machine", "that host", "sshd")),
            payload,
        )


if __name__ == "__main__":
    unittest.main()
