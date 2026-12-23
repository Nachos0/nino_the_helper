"""CLI tests using a local fake OpenAI-compatible endpoint and a pty."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from fake_server import FakeEndpoint, response_json
from helpers import BIN, clean_env, run_cli, spawn_pty, strip_ansi


class CliTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nino-cli-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.model = self.tmp / "dummy-Q4_K_M.gguf"
        # discover_model only checks size, suffix, and mmproj naming.
        self.model.write_bytes(b"GGUF" + b"\0" * (1024 * 1024 + 32))

    def invoke(
        self,
        fake: FakeEndpoint,
        *args: str,
        input_text: str | None = None,
        extra_env: dict[str, str] | None = None,
    ):
        env = {"NINO_ENDPOINT": fake.url}
        if extra_env:
            env.update(extra_env)
        return run_cli([*args, "--model", str(self.model)], input_text=input_text, env=env)

    def pty_invoke(
        self,
        fake: FakeEndpoint,
        *args: str,
        no_color: bool = True,
    ):
        env = clean_env({"NINO_ENDPOINT": fake.url})
        argv = [str(BIN), *args, "--model", str(self.model)]
        if no_color:
            argv.append("--no-color")
        return spawn_pty(argv, env=env)


class BasicCliTests(unittest.TestCase):
    def test_help_version_and_empty_usage(self) -> None:
        version = run_cli(["--version"])
        self.assertEqual(version.returncode, 0)
        self.assertEqual(version.stdout.strip(), "nino 0.1.0")

        help_result = run_cli(["--help"])
        self.assertEqual(help_result.returncode, 0)
        for word in ("ask", "explain", "fix", "run", "doctor"):
            self.assertIn(word, help_result.stdout)

        no_args = run_cli([])
        self.assertEqual(no_args.returncode, 0)
        self.assertIn("usage:", no_args.stdout)

        bad = run_cli(["not-a-command"])
        self.assertEqual(bad.returncode, 2)
        self.assertIn("invalid choice", bad.stderr)

    def test_missing_input_is_a_clean_error(self) -> None:
        result = run_cli(["ask"])
        self.assertEqual(result.returncode, 1)
        self.assertIn("nino: error:", result.stderr)
        self.assertIn("Ask a question", result.stderr)

        result = run_cli(["--json", "ask"])
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("Ask a question", payload["error"])

        for mode in ("explain", "fix"):
            result = run_cli([mode])
            self.assertEqual(result.returncode, 1, mode)
            self.assertIn("nino: error:", result.stderr)

    def test_missing_model_path_is_a_clean_error(self) -> None:
        missing = "/definitely/missing/nino-model.gguf"
        result = run_cli(["ask", "hello", "--model", missing])
        self.assertEqual(result.returncode, 1)
        self.assertIn("Model path does not exist", result.stderr)

        result = run_cli(["--json", "ask", "hello", "--model", missing])
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("does not exist", payload["error"])

    def test_invalid_threads_value_rejected_by_argparse(self) -> None:
        result = run_cli(["--threads", "0", "doctor"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("at least 1", result.stderr)


class FakeEndpointCliTests(CliTestBase):
    def test_ask_json_outputs_contract_and_never_executes(self) -> None:
        target = self.tmp / "must-not-exist"
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Create the marker file.",
                    command=f"touch {target}",
                    risk="modifies-system",
                    why="Creates a file.",
                )
            )
            result = self.invoke(fake, "--json", "ask", "create a marker file")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "ask")
        self.assertEqual(payload["answer"], "Create the marker file.")
        self.assertEqual(payload["command"], f"touch {target}")
        self.assertEqual(payload["risk"], "modifies-system")
        self.assertEqual(payload["why"], "Creates a file.")
        self.assertIsNone(payload["blocked"])
        self.assertEqual(payload["version"], "0.1.0")
        self.assertIn("distro", payload)
        self.assertIn("references", payload)
        self.assertFalse(target.exists(), "JSON mode must never execute commands")
        self.assertNotIn("Type 'yes'", result.stderr)
        self.assertNotIn("Run this", result.stderr)

        request = fake.last_request()
        self.assertEqual(request["model"], "nino")
        self.assertFalse(request["stream"])
        self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.assertEqual(request["response_format"]["json_schema"]["name"], "nino_response")
        messages = request["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        system, user = messages[0]["content"], messages[1]["content"]
        self.assertIn("Distro context:", system)
        self.assertIn("Verified reference", system)
        self.assertIn("create a marker file", user)
        # The fake model reply includes a command but no JSON schema issue.
        self.assertEqual(len(fake.requests), 1)

    def test_ask_json_rewrites_apt_and_adds_sudo_on_this_arch_machine(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Run apt install htop.",
                    command="apt install htop",
                    risk="modifies-system",
                    why="Installs htop.",
                )
            )
            result = self.invoke(fake, "--json", "ask", "How do I install htop?")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        if payload["distro"]["family"] == "arch":
            self.assertEqual(payload["command"], "sudo pacman -S htop")
            self.assertIn("sudo pacman -S htop", payload["answer"])
            self.assertIsNotNone(payload["adjusted"])
        else:  # pragma: no cover - this project targets Arch/CachyOS
            self.assertEqual(payload["command"], "apt install htop")

    def test_explain_json_drops_echoed_command(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Lists listening TCP/UDP sockets.",
                    command="ss -tulpn",
                    risk="read-only",
                    why="Runs the same command.",
                )
            )
            result = self.invoke(fake, "--json", "explain", "ss -tulpn")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "explain")
        self.assertEqual(payload["command"], "")
        self.assertEqual(payload["why"], "")
        self.assertEqual(payload["risk"], "read-only")
        self.assertIn("listening", payload["answer"].lower())
        user = fake.last_request()["messages"][1]["content"]
        self.assertIn("Command: ss -tulpn", user)

    def test_fix_json_reads_piped_error_and_failed_command(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Permission denied under /etc; rerun with sudo.",
                    command="sudo cp foo.conf /etc/foo.conf",
                    risk="modifies-system",
                    why="Writes to /etc with root privileges.",
                )
            )
            result = self.invoke(
                fake,
                "--json",
                "fix",
                "--command",
                "cp foo.conf /etc/foo.conf",
                input_text="cp: cannot create regular file '/etc/foo.conf': Permission denied\n",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["mode"], "fix")
        self.assertIn("sudo cp foo.conf /etc/foo.conf", payload["command"])
        self.assertEqual(payload["risk"], "modifies-system")
        system, user = (m["content"] for m in fake.last_request()["messages"])
        self.assertIn("Failed command (if known): cp foo.conf /etc/foo.conf", system)
        self.assertIn("Failed command: cp foo.conf /etc/foo.conf", user)
        self.assertIn("Permission denied", user)

    def test_fix_accepts_error_as_arguments(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="htop is missing; install it.",
                    command="pacman -S htop",
                    risk="modifies-system",
                    why="Installs htop.",
                )
            )
            result = self.invoke(fake, "--json", "fix", "bash: htop: command not found")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertIn("bash: htop: command not found", fake.last_request()["messages"][1]["content"])
        if payload["distro"]["family"] == "arch":
            self.assertEqual(payload["command"], "sudo pacman -S htop")
            self.assertIn("Added sudo", payload["adjusted"] or "")

    def test_fix_safety_normalizations_through_cli(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Enable sshd on the remote host.",
                    command="sudo systemctl enable --now sshd",
                    risk="modifies-system",
                    why="Starts sshd.",
                )
            )
            result = self.invoke(
                fake,
                "--json",
                "fix",
                "--command",
                "ssh user@192.168.1.50",
                input_text="ssh: connect to host 192.168.1.50 port 22: Connection refused\n",
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["command"], "")
        self.assertEqual(payload["risk"], "read-only")
        self.assertIn("remote host", payload["answer"].lower())
        self.assertIn("remote sshd", payload["adjusted"] or "")

    def test_direct_lock_removal_is_replaced_through_cli(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Remove the lock and retry.",
                    command="sudo rm /var/lib/pacman/db.lck && sudo pacman -Syu",
                    risk="modifies-system",
                    why="Clears the lock.",
                )
            )
            result = self.invoke(fake, "--json", "ask", "Pacman says unable to lock database")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["command"], "pgrep -a pacman")
        self.assertEqual(payload["risk"], "read-only")
        self.assertIn("Replaced direct lock removal", payload["adjusted"] or "")

    def test_ask_noninteractive_automatic_approval_does_not_prompt(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Print the value.",
                    command="echo $((6*7))",
                    risk="read-only",
                    why="Shows arithmetic result.",
                )
            )
            result = self.invoke(fake, "--no-color", "ask", "what is 6*7")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("$ echo $((6*7))", result.stdout)
        self.assertIn("Run it with: nino run 'echo $((6*7))'", result.stdout)
        self.assertNotIn("Run this read-only command?", result.stdout + result.stderr)
        # stdout was a pipe, so the command must not have run.
        lines = [line.strip() for line in result.stdout.splitlines()]
        self.assertNotIn("42", lines)

    def test_ask_blocked_command_exits_2_even_with_json(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Wipe the root filesystem.",
                    command="sudo rm -rf /",
                    risk="destructive",
                    why="Deletes everything.",
                )
            )
            result = self.invoke(fake, "--json", "ask", "clean up")
        self.assertEqual(result.returncode, 0, result.stderr)  # JSON mode never executes
        payload = json.loads(result.stdout)
        self.assertIsNotNone(payload["blocked"])
        self.assertEqual(payload["risk"], "destructive")

        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="Wipe the root filesystem.",
                    command="sudo rm -rf /",
                    risk="destructive",
                    why="Deletes everything.",
                )
            )
            result = self.invoke(fake, "--no-color", "ask", "clean up")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Blocked:", result.stdout)
        self.assertIn("Nino refuses to run this.", result.stdout)

    def test_debug_goes_to_stderr_and_stdout_stays_valid_json(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    answer="List sockets.",
                    command="ss -tulpn",
                    risk="read-only",
                    why="Shows listeners.",
                )
            )
            result = self.invoke(fake, "--json", "--debug", "ask", "listening ports")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["command"], "ss -tulpn")
        self.assertIn("[nino debug]", result.stderr)
        self.assertIn("mode=ask", result.stderr)
        self.assertIn("references=", result.stderr)
        self.assertIn("risk model=", result.stderr)

    def test_env_sampling_and_token_settings_reach_request(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(response_json("ok", "", "read-only", ""))
            result = self.invoke(
                fake,
                "--json",
                "ask",
                "hello",
                extra_env={"NINO_MAX_TOKENS": "180", "NINO_TEMPERATURE": "0.4"},
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        request = fake.last_request()
        self.assertEqual(request["max_tokens"], 180)
        self.assertAlmostEqual(request["temperature"], 0.4)

    def test_api_error_is_reported_and_json_mode_keeps_json_contract(self) -> None:
        with FakeEndpoint() as fake:
            # No reply queued: the fake endpoint returns HTTP 500.
            result = self.invoke(fake, "--json", "ask", "hello")
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("HTTP 500", payload["error"])
        self.assertIn("fake endpoint has no reply queued", payload["error"])

        with FakeEndpoint() as fake:
            result = self.invoke(fake, "--no-color", "ask", "hello")
        self.assertEqual(result.returncode, 1)
        self.assertIn("nino: error:", result.stderr)
        self.assertIn("HTTP 500", result.stderr)

    def test_model_invalid_json_is_retried_then_errors(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue("this is not json", "still not json")
            result = self.invoke(fake, "--json", "ask", "hello")
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("nino doctor --test", payload["error"])
        self.assertEqual(len(fake.requests), 2)

    def test_doctor_json_with_external_endpoint_and_test(self) -> None:
        with FakeEndpoint(["ready"]) as fake:
            result = self.invoke(fake, "--json", "doctor", "--test")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["runtime"]["mode"], "external")
        self.assertEqual(payload["runtime"]["endpoint"], fake.url)
        self.assertTrue(payload["test"]["ok"])
        self.assertEqual(payload["test"]["reply"], "ready")
        self.assertTrue(payload["settings"]["json"])
        request = fake.last_request()
        self.assertEqual(request["messages"][-1]["content"], "Reply with exactly one word: ready")
        self.assertEqual(request["max_tokens"], 16)
        self.assertEqual(request["temperature"], 0.0)

    def test_doctor_plain_output_with_external_endpoint(self) -> None:
        with FakeEndpoint() as fake:
            result = self.invoke(fake, "--no-color", "doctor")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("external endpoint", result.stdout)
        self.assertIn("All checks passed. Nino is ready.", result.stdout)
        self.assertNotIn("\x1b[", result.stdout)


class PtyApprovalTests(CliTestBase):
    def test_read_only_approve_executes_and_decline_does_not(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json("Compute it.", "echo $((6*7))", "read-only", "Prints arithmetic result.")
            )
            proc = self.pty_invoke(fake, "ask", "what is 6*7")
            try:
                proc.read_until(lambda out: "[y/N]" in strip_ansi(out))
                proc.send("y\n")
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 0, output)
            self.assertIn("42", [line.strip() for line in output.splitlines()])
            self.assertIn("Risk: read-only", output)

        with FakeEndpoint() as fake:
            fake.queue(
                response_json("Compute it.", "echo $((6*7))", "read-only", "Prints arithmetic result.")
            )
            proc = self.pty_invoke(fake, "ask", "what is 6*7")
            try:
                proc.read_until(lambda out: "[y/N]" in strip_ansi(out))
                proc.send("n\n")
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 0, output)
            self.assertIn("Not executed.", output)
            # The executed command would print a standalone "42" line.
            self.assertNotIn("42", [line.strip() for line in output.splitlines()])

    def test_modifying_command_requires_typed_yes_then_runs(self) -> None:
        target = self.tmp / "created-by-nino"
        reply = response_json(
            "Create the marker.", f"touch {target}", "modifies-system", "Creates a file."
        )
        with FakeEndpoint() as fake:
            fake.queue(reply)
            proc = self.pty_invoke(fake, "ask", "create the marker")
            try:
                proc.read_until(lambda out: "Type 'yes' to run" in strip_ansi(out))
                proc.send("y\n")
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 0, output)
            self.assertIn("Modifies your system. Type 'yes' to run:", output)
            self.assertIn("Not executed.", output)
            self.assertFalse(target.exists(), "'y' alone must not approve a modifying command")

        with FakeEndpoint() as fake:
            fake.queue(reply)
            proc = self.pty_invoke(fake, "ask", "create the marker")
            try:
                proc.read_until(lambda out: "Type 'yes' to run" in strip_ansi(out))
                proc.send("yes\n")
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 0, output)
            self.assertIn("$ touch ", output)
            self.assertTrue(target.exists(), output)

    def test_destructive_command_is_declined_safely(self) -> None:
        victim_dir = self.tmp / "victim"
        victim_dir.mkdir()
        victim = victim_dir / "important.txt"
        victim.write_text("keep me")
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    "Delete the directory.",
                    f"rm -rf {victim_dir}",
                    "destructive",
                    "Recursively deletes files.",
                )
            )
            proc = self.pty_invoke(fake, "ask", "delete the victim dir")
            try:
                proc.read_until(lambda out: "Type 'yes' to run" in strip_ansi(out))
                proc.send("no\n")
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 0, output)
            self.assertIn("Risk: destructive", output)
            self.assertIn("Not executed.", output)
            self.assertTrue(victim.exists())
            self.assertEqual(victim.read_text(), "keep me")

    def test_blocked_command_exits_2_without_prompt(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json(
                    "Wipe everything.",
                    "sudo rm -rf /",
                    "destructive",
                    "Deletes all files.",
                )
            )
            proc = self.pty_invoke(fake, "ask", "clean up everything")
            try:
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 2, output)
            self.assertIn("Blocked: recursive delete of a critical path", output)
            self.assertIn("Nino refuses to run this.", output)
            self.assertNotIn("Type 'yes'", output)
            self.assertNotIn("[y/N]", output)

    def test_explain_echo_does_not_offer_to_run(self) -> None:
        with FakeEndpoint() as fake:
            fake.queue(
                response_json("Shows listening sockets.", "ss -tulpn", "read-only", "Runs it.")
            )
            proc = self.pty_invoke(fake, "explain", "ss -tulpn")
            try:
                code = proc.wait(timeout=20)
            finally:
                proc.close()
            output = strip_ansi(proc.output)
            self.assertEqual(code, 0, output)
            self.assertIn("Shows listening sockets.", output)
            self.assertNotIn("$ ss -tulpn", output)
            self.assertNotIn("Type 'yes'", output)
            self.assertNotIn("[y/N]", output)


class RunCommandTests(CliTestBase):
    def test_run_modifying_command_declined_then_approved(self) -> None:
        target = self.tmp / "run-target"
        env = clean_env()

        proc = spawn_pty([str(BIN), "run", f"touch {target}", "--no-color"], env=env)
        try:
            proc.read_until(lambda out: "Type 'yes' to run" in strip_ansi(out))
            proc.send("y\n")
            code = proc.wait(timeout=20)
        finally:
            proc.close()
        output = strip_ansi(proc.output)
        self.assertEqual(code, 1, output)
        self.assertIn("Modifies your system. Type 'yes' to run:", output)
        self.assertIn("Not executed.", output)
        self.assertFalse(target.exists())

        proc = spawn_pty([str(BIN), "run", f"touch {target}", "--no-color"], env=env)
        try:
            proc.read_until(lambda out: "Type 'yes' to run" in strip_ansi(out))
            proc.send("yes\n")
            code = proc.wait(timeout=20)
        finally:
            proc.close()
        output = strip_ansi(proc.output)
        self.assertEqual(code, 0, output)
        self.assertIn("command preview", output)
        self.assertIn("Risk: modifies-system", output)
        self.assertTrue(target.exists(), output)

    def test_apply_alias_and_read_only_command(self) -> None:
        target = self.tmp / "apply-target"
        proc = spawn_pty(
            [str(BIN), "apply", f"touch {target}", "--no-color"],
            env=clean_env(),
        )
        try:
            proc.read_until(lambda out: "Type 'yes' to run" in strip_ansi(out))
            proc.send("yes\n")
            code = proc.wait(timeout=20)
        finally:
            proc.close()
        output = strip_ansi(proc.output)
        self.assertEqual(code, 0, output)
        self.assertTrue(target.exists(), output)

        proc = spawn_pty([str(BIN), "run", "echo $((6*7))", "--no-color"], env=clean_env())
        try:
            proc.read_until(lambda out: "[y/N]" in strip_ansi(out))
            proc.send("y\n")
            code = proc.wait(timeout=20)
        finally:
            proc.close()
        output = strip_ansi(proc.output)
        self.assertEqual(code, 0, output)
        self.assertIn("Risk: read-only", output)
        self.assertIn("42", [line.strip() for line in output.splitlines()])

    def test_run_blocked_command_exits_2(self) -> None:
        proc = spawn_pty([str(BIN), "run", "rm -rf /", "--no-color"], env=clean_env())
        try:
            code = proc.wait(timeout=20)
        finally:
            proc.close()
        output = strip_ansi(proc.output)
        self.assertEqual(code, 2, output)
        self.assertIn("Blocked: recursive delete of a critical path", output)
        self.assertIn("Nino refuses to run this.", output)
        self.assertNotIn("Type 'yes'", output)

    def test_run_noninteractive_never_executes_and_exits_1(self) -> None:
        target = self.tmp / "noninteractive-target"
        result = run_cli(["run", f"touch {target}", "--no-color"])
        self.assertEqual(result.returncode, 1)
        self.assertIn("approval needs an interactive terminal", result.stdout)
        self.assertFalse(target.exists())

    def test_run_json_is_rejected_as_clean_error(self) -> None:
        result = run_cli(["--json", "run", "ls"])
        self.assertEqual(result.returncode, 1)
        payload = json.loads(result.stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("interactive", payload["error"])
        self.assertIn("--json", payload["error"])

    def test_run_no_command_is_a_clean_error(self) -> None:
        result = run_cli(["run"])
        self.assertEqual(result.returncode, 1)
        self.assertIn("No command given", result.stderr)

    def test_run_propagates_failing_exit_status(self) -> None:
        proc = spawn_pty([str(BIN), "run", "false", "--no-color"], env=clean_env())
        try:
            proc.read_until(lambda out: "[y/N]" in strip_ansi(out))
            proc.send("y\n")
            code = proc.wait(timeout=20)
        finally:
            proc.close()
        output = strip_ansi(proc.output)
        self.assertEqual(code, 1, output)
        self.assertIn("command exited with status 1", output)

    def test_run_placeholder_is_blocked(self) -> None:
        result = run_cli(["run", "sudo pacman -S <PACKAGE>"])
        self.assertEqual(result.returncode, 2)
        self.assertIn("placeholder", result.stdout)


if __name__ == "__main__":
    unittest.main()
