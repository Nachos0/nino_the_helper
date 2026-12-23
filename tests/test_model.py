"""Unit tests for GGUF model discovery and metadata parsing."""

from __future__ import annotations

import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from nino.errors import ModelNotFoundError
from nino.model import (
    ModelInfo,
    discover_model,
    format_bytes,
    is_mmproj,
    read_gguf_metadata,
)

from helpers import ROOT, DEFAULT_MODEL


def _gguf_str(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv_string(key: str, value: str) -> bytes:
    return _gguf_str(key) + struct.pack("<I", 8) + _gguf_str(value)


def _kv_scalar(key: str, type_id: int, value: int | float) -> bytes:
    fmt = {4: "<I", 5: "<i", 6: "<f", 10: "<Q", 11: "<q", 12: "<d"}.get(type_id)
    if fmt is None:
        raise ValueError(f"unsupported test scalar type {type_id}")
    return _gguf_str(key) + struct.pack("<I", type_id) + struct.pack(fmt, value)


def _kv_string_array(key: str, values: list[str]) -> bytes:
    payload = b"".join(_gguf_str(v) for v in values)
    return (
        _gguf_str(key)
        + struct.pack("<I", 9)
        + struct.pack("<I", 8)
        + struct.pack("<Q", len(values))
        + payload
    )


def write_fake_gguf(
    path: Path,
    *,
    architecture: str | None = "qwen35",
    file_type: int = 15,
    pad_to: int = 1024 * 1024 + 64,
) -> Path:
    kvs: list[bytes] = []
    if architecture:
        kvs += [
            _kv_string("general.architecture", architecture),
            _kv_string("general.name", "Test Model"),
            _kv_scalar("general.file_type", 4, file_type),
            _kv_scalar("general.parameter_count", 10, 2_000_000_000),
            _kv_scalar(f"{architecture}.context_length", 4, 4096),
            _kv_scalar(f"{architecture}.block_count", 4, 24),
            _kv_scalar(f"{architecture}.embedding_length", 4, 2048),
            _kv_string("tokenizer.chat_template", "x" * 300),  # skipped (>256 chars)
            _kv_string_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
            _kv_string("general.quantization_version", "2"),
        ]
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kvs))
    body = header + b"".join(kvs)
    if len(body) < pad_to:
        body += b"\0" * (pad_to - len(body))
    path.write_bytes(body)
    return path


class ModelDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nino-model-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_prefers_q4_k_m_and_ignores_mmproj(self) -> None:
        q8 = write_fake_gguf(self.tmp / "Demo-Q8_0.gguf")
        q4 = write_fake_gguf(self.tmp / "Demo-Q4_K_M.gguf")
        mmproj = write_fake_gguf(self.tmp / "mmproj-Demo-BF16.gguf")
        (self.tmp / "notes.txt").write_text("ignore me")
        info = discover_model(self.tmp, with_metadata=True)
        self.assertEqual(info.path, q4)
        self.assertEqual(info.quant, "Q4_K_M")
        self.assertEqual(info.architecture, "qwen35")
        self.assertEqual(info.name, "Test Model")
        self.assertEqual(info.file_type, 15)
        self.assertEqual(info.context_length, 4096)
        self.assertEqual(info.block_count, 24)
        self.assertEqual(info.embedding_length, 2048)
        self.assertEqual(info.param_count, 2_000_000_000)
        self.assertEqual(info.ignored, (mmproj,))
        self.assertEqual(info.search_dir, self.tmp)
        self.assertNotEqual(q8, info.path)

    def test_file_type_fallback_when_filename_has_no_quant(self) -> None:
        path = write_fake_gguf(self.tmp / "mystery.gguf", file_type=15)
        info = discover_model(path, with_metadata=True)
        self.assertEqual(info.quant, "Q4_K_M")
        self.assertEqual(info.path, path)

    def test_filename_quant_wins_without_metadata(self) -> None:
        path = write_fake_gguf(self.tmp / "Demo-Q5_K_M.gguf", file_type=15)
        info = discover_model(path, with_metadata=False)
        self.assertEqual(info.quant, "Q5_K_M")
        self.assertIsNone(info.architecture)
        self.assertEqual(info.size_bytes, path.stat().st_size)
        self.assertAlmostEqual(info.size_gib, path.stat().st_size / (1024**3))

    def test_explicit_missing_path_is_an_error(self) -> None:
        with self.assertRaises(ModelNotFoundError) as ctx:
            discover_model(self.tmp / "missing-dir")
        self.assertIn("does not exist", str(ctx.exception))

    def test_missing_default_dir_mentions_expected_location(self) -> None:
        with self.assertRaises(ModelNotFoundError) as ctx:
            discover_model(None, default_dir=self.tmp / "nope")
        self.assertIn("No local model found", str(ctx.exception))
        self.assertIn("--model", str(ctx.exception))

    def test_rejects_non_gguf_and_mmproj_and_tiny_files(self) -> None:
        other = self.tmp / "model.bin"
        other.write_bytes(b"x" * (1024 * 1024 + 10))
        with self.assertRaises(ModelNotFoundError):
            discover_model(other)

        mmproj = self.tmp / "mmproj-model.gguf"
        write_fake_gguf(mmproj)
        with self.assertRaises(ModelNotFoundError) as ctx:
            discover_model(mmproj)
        self.assertIn("mmproj", str(ctx.exception))

        tiny = self.tmp / "tiny-Q4_K_M.gguf"
        tiny.write_bytes(b"GGUF" + b"\0" * 100)
        with self.assertRaises(ModelNotFoundError) as ctx:
            discover_model(tiny)
        self.assertIn("suspiciously small", str(ctx.exception))

    def test_empty_directory_is_an_error(self) -> None:
        empty = self.tmp / "empty"
        empty.mkdir()
        write_fake_gguf(empty / "mmproj-only.gguf")
        (empty / "readme.txt").write_text("no model here")
        with self.assertRaises(ModelNotFoundError) as ctx:
            discover_model(empty)
        self.assertIn("No text GGUF model found", str(ctx.exception))

    def test_read_gguf_metadata_rejects_bad_input(self) -> None:
        bad = self.tmp / "bad.gguf"
        bad.write_bytes(b"NOTGGUF")
        with self.assertRaises(ValueError):
            read_gguf_metadata(bad)

        truncated = self.tmp / "trunc.gguf"
        truncated.write_bytes(b"GGUF" + struct.pack("<I", 3))
        with self.assertRaises((ValueError, struct.error)):
            read_gguf_metadata(truncated)

    def test_is_mmproj_and_format_bytes(self) -> None:
        self.assertTrue(is_mmproj(Path("mmproj-Qwen-BF16.gguf")))
        self.assertTrue(is_mmproj(Path("MMPROJ.gguf")))
        self.assertFalse(is_mmproj(Path("Qwen3.5-2B-Q4_K_M.gguf")))
        self.assertEqual(format_bytes(512), "512 B")
        self.assertEqual(format_bytes(1024), "1.00 KiB")
        self.assertEqual(format_bytes(1024**2), "1.00 MiB")
        self.assertEqual(format_bytes(1024**3), "1.00 GiB")

    def test_model_display_name(self) -> None:
        info = ModelInfo(path=Path("/models/foo-Q4_K_M.gguf"), size_bytes=10)
        self.assertEqual(info.display_name, "foo-Q4_K_M.gguf")

    @unittest.skipUnless(DEFAULT_MODEL.is_file(), "local Qwen3.5-2B GGUF not installed")
    def test_real_default_model_metadata(self) -> None:
        info = discover_model(with_metadata=True)
        self.assertEqual(info.path, DEFAULT_MODEL)
        self.assertEqual(info.quant, "Q4_K_M")
        self.assertEqual(info.architecture, "qwen35")
        self.assertGreater(info.size_bytes, 1024**3)
        self.assertEqual(info.block_count, 24)
        self.assertEqual(info.embedding_length, 2048)


if __name__ == "__main__":
    unittest.main()
