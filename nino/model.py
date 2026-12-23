"""GGUF model discovery and lightweight metadata inspection."""

from __future__ import annotations

import struct
from dataclasses import dataclass
import os
from pathlib import Path

from .errors import ModelNotFoundError

def _default_model_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("NINO_MODEL_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.extend([
        Path.home() / ".local/share/nino/models",
        Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.5-2B-GGUF",
        Path(__file__).resolve().parent.parent / "models",
    ])
    # de-dupe while preserving order
    seen = set()
    out = []
    for d in dirs:
        p = str(d)
        if p not in seen:
            seen.add(p)
            out.append(d)
    return out

# Backward-compat name (primary default location)
DEFAULT_MODEL_DIR = _default_model_dirs()[0]

# GGUF file type enum for common quantizations.
GGUF_FILE_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
}

# Preference order for small CPU-friendly text models.
_QUANT_PREFERENCE = ("Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0")

_GGUF_SCALAR_SIZES = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


@dataclass(frozen=True)
class ModelInfo:
    path: Path
    size_bytes: int
    quant: str | None = None
    architecture: str | None = None
    name: str | None = None
    param_count: int | None = None
    context_length: int | None = None
    block_count: int | None = None
    embedding_length: int | None = None
    file_type: int | None = None
    ignored: tuple[Path, ...] = ()
    search_dir: Path | None = None

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024**3)

    @property
    def display_name(self) -> str:
        return self.path.name


def is_mmproj(path: Path) -> bool:
    return "mmproj" in path.name.lower()


def _quant_from_filename(name: str) -> str | None:
    upper = name.upper()
    for quant in (
        "Q8_0",
        "Q6_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_0",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_1",
        "Q4_0",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K",
        "IQ4_XS",
        "IQ3_XXS",
        "IQ2_XXS",
    ):
        if quant in upper:
            return quant
    return None


def _read_gguf_string(handle, *, decode: bool = True) -> str:
    length = struct.unpack("<Q", handle.read(8))[0]
    if length > 16 * 1024 * 1024:
        raise ValueError("GGUF string is unreasonably large")
    data = handle.read(length)
    return data.decode("utf-8", "replace") if decode else ""


def _skip_gguf_value(handle, value_type: int) -> None:
    size = _GGUF_SCALAR_SIZES.get(value_type)
    if size is not None:
        handle.seek(size, 1)
        return
    if value_type == 8:  # string
        length = struct.unpack("<Q", handle.read(8))[0]
        handle.seek(length, 1)
        return
    if value_type == 9:  # array
        element_type = struct.unpack("<I", handle.read(4))[0]
        count = struct.unpack("<Q", handle.read(8))[0]
        elem_size = _GGUF_SCALAR_SIZES.get(element_type)
        if elem_size is not None:
            handle.seek(elem_size * count, 1)
            return
        if element_type == 8:
            for _ in range(count):
                length = struct.unpack("<Q", handle.read(8))[0]
                handle.seek(length, 1)
            return
        raise ValueError(f"unsupported GGUF array element type {element_type}")
    raise ValueError(f"unsupported GGUF value type {value_type}")


def _read_scalar(handle, value_type: int):
    fmt = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }.get(value_type)
    if fmt is None:
        raise ValueError(f"unsupported GGUF scalar type {value_type}")
    return struct.unpack(fmt, handle.read(struct.calcsize(fmt)))[0]


def read_gguf_metadata(path: str | Path) -> dict[str, object]:
    """Read selected scalar metadata from a GGUF file (stdlib only)."""
    metadata: dict[str, object] = {}
    with open(path, "rb") as handle:
        magic = handle.read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        version = struct.unpack("<I", handle.read(4))[0]
        if version not in (1, 2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        _tensor_count = struct.unpack("<Q", handle.read(8))[0]
        kv_count = struct.unpack("<Q", handle.read(8))[0]
        for _ in range(kv_count):
            key = _read_gguf_string(handle)
            value_type = struct.unpack("<I", handle.read(4))[0]
            if value_type == 8:  # string: skip chat templates and vocabulary arrays
                value = _read_gguf_string(handle)
                if len(value) <= 256:
                    metadata[key] = value
            elif value_type == 9:
                _skip_gguf_value(handle, value_type)
            elif value_type in _GGUF_SCALAR_SIZES:
                metadata[key] = _read_scalar(handle, value_type)
            else:
                _skip_gguf_value(handle, value_type)
    return metadata


def _candidate_score(path: Path) -> tuple[int, int, int]:
    quant = _quant_from_filename(path.name)
    try:
        rank = _QUANT_PREFERENCE.index(quant) if quant in _QUANT_PREFERENCE else len(_QUANT_PREFERENCE)
    except ValueError:
        rank = len(_QUANT_PREFERENCE)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    return (rank, -size, len(path.name))


def discover_model(
    configured: str | Path | None = None,
    *,
    default_dir: str | Path | None = None,
    with_metadata: bool = False,
) -> ModelInfo:
    """Find the best text GGUF model.

    `configured` may be a .gguf file or a directory. If it points to a missing
    path it is treated as a hard error. When not configured, Nino checks common
    local model locations (including an existing LM Studio model cache) but
    does not depend on LM Studio itself.
    """
    explicit = configured is not None and str(configured).strip() != ""
    ignored: list[Path] = []

    if explicit:
        target = Path(configured).expanduser()
        if not target.exists():
            raise ModelNotFoundError(
                f"Model path does not exist: {target}\n"
                "Pass a .gguf file or directory via --model or NINO_MODEL."
            )
        candidates = [target]
    else:
        if default_dir is not None:
            candidates = [Path(default_dir).expanduser()]
        else:
            candidates = _default_model_dirs()
        # Pick the first existing candidate dir/file that contains/Is a usable model.
        target = None
        for cand in candidates:
            if cand.exists():
                target = cand
                break
        if target is None:
            checked = "\n".join(f"  - {p}" for p in candidates)
            raise ModelNotFoundError(
                "No local GGUF model found. Checked:\n"
                f"{checked}\n"
                "Pass --model PATH (or set NINO_MODEL)."
            )

    # When scanning default locations, prefer the first location that actually has a text model.
    targets_to_try = [target] if explicit else [p for p in ([_f for _f in [target]] + [c for c in candidates if c.exists() and c != target])]
    # but easier: if explicit use [target]; else try all existing candidates in order
    if not explicit:
        targets_to_try = [p for p in candidates if p.exists()]

    last_err: ModelNotFoundError | None = None
    selected: Path | None = None
    search_dir: Path | None = None
    for t in targets_to_try:
        try:
            if t.is_file():
                if t.suffix.lower() != ".gguf":
                    raise ModelNotFoundError(f"Not a GGUF model file: {t}")
                if is_mmproj(t):
                    raise ModelNotFoundError(
                        f"{t.name} is a multimodal projector (mmproj), not a text model.\n"
                        "Pass the Qwen3.5-2B-Q4_K_M.gguf file (or its directory) instead."
                    )
                selected = t
                search_dir = t.parent
                break
            if t.is_dir():
                search_dir = t
                found: list[Path] = []
                for path in sorted(t.iterdir()):
                    if not path.is_file() or path.suffix.lower() != ".gguf":
                        continue
                    if path.name.lower().endswith(".part"):
                        continue
                    if is_mmproj(path):
                        ignored.append(path)
                        continue
                    found.append(path)
                if not found:
                    raise ModelNotFoundError(
                        f"No text GGUF model found in {t}\n"
                        "Expected a file such as Qwen3.5-2B-Q4_K_M.gguf."
                    )
                found.sort(key=_candidate_score)
                selected = found[0]
                break
            raise ModelNotFoundError(f"Model path is not a file or directory: {t}")
        except ModelNotFoundError as e:
            last_err = e
            selected = None
            continue
    if selected is None:
        if last_err:
            raise last_err
        checked = "\n".join(f"  - {p}" for p in candidates)
        raise ModelNotFoundError("No local GGUF model found. Checked:\n" + checked)

    try:
        size = selected.stat().st_size
    except OSError as exc:
        raise ModelNotFoundError(f"Cannot read model file {selected}: {exc}") from exc
    if size < 1024 * 1024:
        raise ModelNotFoundError(
            f"Model file is suspiciously small ({size} bytes): {selected}\n"
            "The download may be incomplete."
        )

    quant = _quant_from_filename(selected.name)
    architecture = name = None
    param_count = context_length = block_count = embedding_length = None
    file_type = None
    if with_metadata:
        try:
            meta = read_gguf_metadata(selected)
        except (OSError, ValueError, struct.error):
            meta = {}
        architecture = str(meta["general.architecture"]) if "general.architecture" in meta else None
        name = str(meta["general.name"]) if "general.name" in meta else None
        param_count = (
            int(meta["general.parameter_count"]) if "general.parameter_count" in meta else None
        )
        raw_ft = meta.get("general.file_type")
        file_type = int(raw_ft) if isinstance(raw_ft, (int, float)) else None
        if quant is None and file_type in GGUF_FILE_TYPES:
            quant = GGUF_FILE_TYPES[file_type]
        if architecture:
            context_length = _meta_int(meta, f"{architecture}.context_length")
            block_count = _meta_int(meta, f"{architecture}.block_count")
            embedding_length = _meta_int(meta, f"{architecture}.embedding_length")

    return ModelInfo(
        path=selected,
        size_bytes=size,
        quant=quant,
        architecture=architecture,
        name=name,
        param_count=param_count,
        context_length=context_length,
        block_count=block_count,
        embedding_length=embedding_length,
        file_type=file_type,
        ignored=tuple(ignored),
        search_dir=search_dir,
    )


def _meta_int(meta: dict[str, object], key: str) -> int | None:
    value = meta.get(key)
    if isinstance(value, (int, float)):
        return int(value)
    return None


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    return f"{size} B"
