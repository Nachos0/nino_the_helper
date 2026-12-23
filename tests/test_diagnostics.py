"""Unit tests for doctor report collection and rendering."""

from __future__ import annotations

import io
import unittest
from unittest import mock

from nino.config import Settings
from nino.diagnostics import collect_report, render_report


class DoctorTests(unittest.TestCase):
    def test_missing_model_is_reported_not_raised(self) -> None:
        settings = Settings(model="/definitely/missing/nino-model.gguf")
        report = collect_report(settings, test=False)
        self.assertFalse(report["ok"])
        self.assertFalse(report["model"]["ok"])
        self.assertIn("does not exist", report["model"]["error"])
        check_names = [check["name"] for check in report["checks"]]
        self.assertIn("python", check_names)
        self.assertIn("model", check_names)
        self.assertIn("runtime", check_names)
        self.assertIn("approval", check_names)
        self.assertIsNone(report["test"])
        self.assertEqual(report["settings"]["threads"], settings.resolved_threads())
        self.assertEqual(report["settings"]["ctx_size"], settings.ctx_size)

        out = io.StringIO()
        render_report(report, color=False, out=out)
        text = out.getvalue()
        self.assertIn("Nino", text)
        self.assertIn("doctor", text)
        self.assertIn("FAIL", text)
        self.assertIn("Problems:", text)
        self.assertIn("model", text)
        self.assertNotIn("\x1b[", text)

    def test_missing_model_with_test_reports_error_without_starting_server(self) -> None:
        settings = Settings(model="/definitely/missing/nino-model.gguf")
        report = collect_report(settings, test=True)
        self.assertFalse(report["ok"])
        self.assertFalse(report["test"]["ok"])
        self.assertEqual(report["test"]["error"], "model unavailable")
        self.assertIn("model test", [check["name"] for check in report["checks"] if not check["ok"]])

        out = io.StringIO()
        render_report(report, color=True, out=out)
        self.assertIn("\x1b[", out.getvalue())
        self.assertIn("model unavailable", out.getvalue())

    def test_report_has_expected_structure(self) -> None:
        report = collect_report(Settings(), test=False)
        for key in ("ok", "version", "system", "distro", "model", "runtime", "settings", "checks", "test"):
            self.assertIn(key, report)
        self.assertIn("physical_cores", report["system"])
        self.assertIn("logical_cores", report["system"])
        self.assertIn("flags", report["system"])
        self.assertEqual(report["test"], None)
        # The approval check is always present and passing.
        approval = next(c for c in report["checks"] if c["name"] == "approval")
        self.assertTrue(approval["ok"])

    def test_external_endpoint_mode_is_reported(self) -> None:
        settings = Settings(model="/definitely/missing/model.gguf", endpoint="http://127.0.0.1:9999")
        report = collect_report(settings, test=False)
        self.assertTrue(report["runtime"]["ok"])
        self.assertEqual(report["runtime"]["mode"], "external")
        self.assertEqual(report["runtime"]["endpoint"], "http://127.0.0.1:9999")
        out = io.StringIO()
        render_report(report, color=False, out=out)
        self.assertIn("external endpoint", out.getvalue())
        self.assertIn("Endpoint", out.getvalue())

    def test_render_success_report(self) -> None:
        report = {
            "ok": True,
            "version": "0.1.0",
            "system": {
                "kernel": "7.0.0-test",
                "machine": "x86_64",
                "cpu": "Test CPU",
                "physical_cores": 4,
                "logical_cores": 8,
                "memory_total_mb": 16384,
                "memory_available_mb": 8192,
                "flags": {"sse4_2": True, "avx": True, "avx2": False, "avx512f": False},
            },
            "distro": {
                "pretty_name": "CachyOS Linux",
                "family": "arch",
                "package_manager": "pacman",
                "tools": ["chwd", "pkgfile"],
            },
            "model": {
                "ok": True,
                "name": "Qwen3.5-2B-Q4_K_M.gguf",
                "path": "/models/Qwen3.5-2B-Q4_K_M.gguf",
                "size_human": "1.18 GiB",
                "quant": "Q4_K_M",
                "architecture": "qwen35",
                "context_length": 262144,
                "ignored": ["/models/mmproj.gguf"],
            },
            "runtime": {
                "ok": True,
                "mode": "managed",
                "source": "bundled",
                "path": "/app/vendor/llama.cpp/llama-server",
                "version_output": "version: 1 (test)",
            },
            "settings": {
                "threads": 4,
                "ctx_size": 4096,
                "max_tokens": 260,
                "temperature": 0.15,
            },
            "test": {
                "ok": True,
                "reply": "ready",
                "startup_s": 1.2,
                "generation_s": 0.8,
                "total_s": 2.0,
                "predicted_per_second": 42.0,
            },
            "checks": [{"name": "model", "ok": True, "detail": "x"}],
        }
        out = io.StringIO()
        render_report(report, color=False, out=out)
        text = out.getvalue()
        self.assertIn("CachyOS Linux (family=arch, package manager=pacman)", text)
        self.assertIn("Test CPU", text)
        self.assertIn("4 physical / 8 logical cores", text)
        self.assertIn("sse4_2, avx", text)
        self.assertIn("8.0 GiB available of 16.0 GiB", text)
        self.assertIn("Qwen3.5-2B-Q4_K_M.gguf", text)
        self.assertIn("1.18 GiB, Q4_K_M, qwen35, ctx 262144", text)
        self.assertIn("ignored non-text file", text)
        self.assertIn("bundled", text)
        self.assertIn("startup 1.2s + generate 0.8s · 42.0 tok/s", text)
        self.assertIn("All checks passed. Nino is ready.", text)
        self.assertNotIn("Problems:", text)


if __name__ == "__main__":
    unittest.main()
