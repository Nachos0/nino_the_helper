"""Unit tests for configuration env/CLI precedence and hardware helpers."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from nino import config as config_module
from nino.config import (
    DEFAULT_CTX_SIZE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT,
    Settings,
)
from nino.hardware import (
    default_threads,
    logical_cores,
    memory_info_mb,
    physical_cores,
)


class SettingsTests(unittest.TestCase):
    def test_defaults_with_clean_environment(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env()
        self.assertIsNone(settings.model)
        self.assertIsNone(settings.server)
        self.assertIsNone(settings.endpoint)
        self.assertEqual(settings.threads, 0)
        self.assertEqual(settings.ctx_size, DEFAULT_CTX_SIZE)
        self.assertEqual(settings.max_tokens, DEFAULT_MAX_TOKENS)
        self.assertEqual(settings.temperature, DEFAULT_TEMPERATURE)
        self.assertEqual(settings.timeout, DEFAULT_TIMEOUT)
        self.assertFalse(settings.json_output)
        self.assertFalse(settings.debug)
        self.assertFalse(settings.no_color)

    def test_env_overrides(self) -> None:
        env = {
            "NINO_MODEL": "/models/foo.gguf",
            "NINO_LLAMA_SERVER": "/opt/llama/llama-server",
            "NINO_ENDPOINT": "http://127.0.0.1:9999/",
            "NINO_THREADS": "6",
            "NINO_CTX": "8192",
            "NINO_MAX_TOKENS": "512",
            "NINO_TEMPERATURE": "0.2",
            "NINO_TIMEOUT": "120",
            "NINO_DEBUG": "yes",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.model, "/models/foo.gguf")
        self.assertEqual(settings.server, "/opt/llama/llama-server")
        self.assertEqual(settings.endpoint, "http://127.0.0.1:9999")
        self.assertEqual(settings.threads, 6)
        self.assertEqual(settings.ctx_size, 8192)
        self.assertEqual(settings.max_tokens, 512)
        self.assertAlmostEqual(settings.temperature, 0.2)
        self.assertAlmostEqual(settings.timeout, 120.0)
        self.assertTrue(settings.debug)

    def test_explicit_arguments_override_env(self) -> None:
        env = {"NINO_MODEL": "/env.gguf", "NINO_THREADS": "2", "NINO_DEBUG": "0"}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env(
                model="/cli.gguf",
                server="/cli/llama-server",
                threads=4,
                json_output=True,
                debug=True,
                no_color=True,
            )
        self.assertEqual(settings.model, "/cli.gguf")
        self.assertEqual(settings.server, "/cli/llama-server")
        self.assertEqual(settings.threads, 4)
        self.assertTrue(settings.json_output)
        self.assertTrue(settings.debug)
        self.assertTrue(settings.no_color)

    def test_invalid_and_nonpositive_env_values_fall_back(self) -> None:
        env = {
            "NINO_THREADS": "abc",
            "NINO_CTX": "-1",
            "NINO_MAX_TOKENS": "0",
            "NINO_TEMPERATURE": "not-a-number",
            "NINO_TIMEOUT": "-5",
            "NINO_ENDPOINT": "   ",
            "NINO_MODEL": "   ",
            "NINO_LLAMA_SERVER": "",
            "NINO_DEBUG": "off",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.threads, 0)
        self.assertEqual(settings.ctx_size, DEFAULT_CTX_SIZE)
        self.assertEqual(settings.max_tokens, DEFAULT_MAX_TOKENS)
        self.assertEqual(settings.temperature, DEFAULT_TEMPERATURE)
        self.assertEqual(settings.timeout, DEFAULT_TIMEOUT)
        self.assertIsNone(settings.endpoint)
        self.assertIsNone(settings.model)
        self.assertIsNone(settings.server)
        self.assertFalse(settings.debug)

    def test_resolved_threads_and_with_threads(self) -> None:
        settings = Settings()
        self.assertGreaterEqual(settings.resolved_threads(), 1)
        self.assertEqual(settings.resolved_threads(), default_threads())
        tuned = settings.with_threads(3)
        self.assertEqual(tuned.threads, 3)
        self.assertEqual(tuned.resolved_threads(), 3)
        self.assertEqual(settings.threads, 0)  # original unchanged

    def test_default_model_dir(self) -> None:
        expected = (
            os.path.expanduser("~")
            + "/.lmstudio/models/lmstudio-community/Qwen3.5-2B-GGUF"
        )
        self.assertEqual(str(config_module.DEFAULT_MODEL_DIR), expected)


class HardwareTests(unittest.TestCase):
    def test_core_counts_are_positive(self) -> None:
        physical = physical_cores()
        logical = logical_cores()
        defaults = default_threads()
        self.assertGreaterEqual(physical, 1)
        self.assertGreaterEqual(logical, 1)
        self.assertGreaterEqual(defaults, 1)
        self.assertLessEqual(defaults, logical)
        self.assertLessEqual(defaults, max(physical, 1))

    def test_memory_info(self) -> None:
        info = memory_info_mb()
        if info is None:
            self.skipTest("/proc/meminfo unavailable")
        available, total = info
        self.assertGreater(total, 0)
        self.assertGreater(available, 0)
        self.assertLessEqual(available, total)


if __name__ == "__main__":
    unittest.main()
