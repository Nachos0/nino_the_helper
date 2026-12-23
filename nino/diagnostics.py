"""Environment and integration diagnostics behind `nino doctor`."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .config import Settings
from .distro import DistroInfo, detect_distro
from .errors import NinoError
from .hardware import default_threads, logical_cores, memory_info_mb, physical_cores
from .model import ModelInfo, discover_model, format_bytes
from .runtime import LlamaConnection, find_runtime_server, project_root
from .ui import paint


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _cpu_flags() -> dict[str, bool]:
    flags: set[str] = set()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                break
    except OSError:
        pass
    return {"sse4_2": "sse4_2" in flags, "avx": "avx" in flags, "avx2": "avx2" in flags, "avx512f": "avx512f" in flags}


def _mib_to_human(mib: int) -> str:
    if mib >= 1024:
        return f"{mib / 1024:.1f} GiB"
    return f"{mib} MiB"


def _runtime_version_line(path: Path) -> str | None:
    try:
        completed = subprocess.run(
            [str(path), "--version"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (completed.stdout or "") + (completed.stderr or "")
    for line in output.splitlines():
        if line.strip():
            return line.strip()[:160]
    return None


def collect_report(settings: Settings, *, test: bool = False) -> dict[str, Any]:
    """Collect checks without modifying the system. Never leaves a server up."""
    checks: list[dict[str, Any]] = []

    python_ok = sys.version_info >= (3, 10)
    checks.append(
        {
            "name": "python",
            "ok": python_ok,
            "detail": platform.python_version() + ("" if python_ok else " (3.10+ required)"),
        }
    )

    distro: DistroInfo = detect_distro()
    mem = memory_info_mb()
    system = {
        "kernel": platform.release(),
        "machine": platform.machine(),
        "cpu": _cpu_model(),
        "physical_cores": physical_cores(),
        "logical_cores": logical_cores(),
        "default_threads": default_threads(),
        "memory_total_mb": mem[1] if mem else None,
        "memory_available_mb": mem[0] if mem else None,
        "flags": _cpu_flags(),
    }

    model_info: ModelInfo | None = None
    model_report: dict[str, Any] = {"ok": False}
    try:
        model_info = discover_model(settings.model, with_metadata=True)
        model_report = {
            "ok": True,
            "path": str(model_info.path),
            "name": model_info.display_name,
            "size_bytes": model_info.size_bytes,
            "size_human": format_bytes(model_info.size_bytes),
            "quant": model_info.quant,
            "architecture": model_info.architecture,
            "context_length": model_info.context_length,
            "block_count": model_info.block_count,
            "embedding_length": model_info.embedding_length,
            "file_type": model_info.file_type,
            "ignored": [str(p) for p in model_info.ignored],
        }
        checks.append({"name": "model", "ok": True, "detail": model_info.display_name})
    except NinoError as exc:
        model_report["error"] = str(exc)
        checks.append({"name": "model", "ok": False, "detail": str(exc).splitlines()[0]})

    runtime_report: dict[str, Any] = {"ok": False, "endpoint": settings.endpoint}
    if settings.endpoint:
        runtime_report = {
            "ok": True,
            "mode": "external",
            "endpoint": settings.endpoint,
            "detail": "Using NINO_ENDPOINT; bundled runtime will not be started",
        }
        checks.append({"name": "runtime", "ok": True, "detail": f"endpoint {settings.endpoint}"})
    else:
        try:
            server_path, source = find_runtime_server(settings.server)
            version = _runtime_version_line(server_path)
            bundled_version: str | None = None
            if source == "bundled":
                version_file = project_root() / "vendor" / "llama.cpp" / "VERSION"
                try:
                    bundled_version = version_file.read_text(encoding="utf-8").strip()
                except OSError:
                    bundled_version = None
            runtime_report = {
                "ok": True,
                "mode": "managed",
                "path": str(server_path),
                "source": source,
                "version_output": version,
                "bundle_version": bundled_version,
            }
            checks.append({"name": "runtime", "ok": True, "detail": f"{source}: {server_path}"})
        except NinoError as exc:
            runtime_report["error"] = str(exc)
            checks.append({"name": "runtime", "ok": False, "detail": str(exc).splitlines()[0]})

    test_report: dict[str, Any] | None = None
    if test:
        test_report = {"ok": False}
        if model_info is None:
            test_report["error"] = "model unavailable"
        elif not runtime_report.get("ok"):
            test_report["error"] = "runtime unavailable"
        else:
            try:
                with LlamaConnection(settings, model_info) as client:
                    result = client.chat(
                        [{"role": "user", "content": "Reply with exactly one word: ready"}],
                        max_tokens=16,
                        temperature=0.0,
                    )
                reply = (result.content or "").strip()
                timings = result.timings or {}
                predicted = timings.get("predicted_per_second")
                test_report = {
                    "ok": bool(reply),
                    "reply": reply[:200],
                    "startup_s": round(result.startup, 2),
                    "generation_s": round(result.elapsed, 2),
                    "total_s": round(result.startup + result.elapsed, 2),
                    "predicted_per_second": round(float(predicted), 1)
                    if isinstance(predicted, (int, float))
                    else None,
                    "finish_reason": result.finish_reason,
                }
                if not reply:
                    test_report["error"] = "model returned an empty reply"
            except Exception as exc:  # doctor must report failures, never crash
                test_report["error"] = str(exc)
                test_report["ok"] = False
        checks.append(
            {
                "name": "model test",
                "ok": bool(test_report.get("ok")),
                "detail": test_report.get("error")
                or f"replied in {test_report.get('total_s')}s",
            }
        )

    checks.append(
        {
            "name": "approval",
            "ok": True,
            "detail": "commands are previewed and require explicit approval",
        }
    )
    ok = all(bool(check["ok"]) for check in checks)
    return {
        "ok": ok,
        "version": __version__,
        "system": system,
        "distro": {
            "id": distro.id,
            "name": distro.name,
            "pretty_name": distro.pretty_name,
            "family": distro.family,
            "package_manager": distro.package_manager,
            "label": distro.label,
            "aur_helpers": list(distro.aur_helpers),
            "tools": list(distro.tools),
        },
        "model": model_report,
        "runtime": runtime_report,
        "settings": {
            "threads": settings.resolved_threads(),
            "ctx_size": settings.ctx_size,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
            "timeout_s": settings.timeout,
            "json": settings.json_output,
            "debug": settings.debug,
        },
        "checks": checks,
        "test": test_report,
    }


def render_report(report: dict[str, Any], *, color: bool, out: TextIO = sys.stdout) -> None:
    def put(label: str, text: str = "", *, style: str = "") -> None:
        pad = f"{label:<10}"
        out.write(paint(pad, "bold", color) + " " + paint(text, style, color) + "\n")

    def status_line(label: str, ok: bool, text: str, *, style: str = "") -> None:
        mark = paint("OK", "green", color) if ok else paint("FAIL", "red", color)
        pad = f"{label:<10}"
        out.write(paint(pad, "bold", color) + " " + mark + " " + paint(text, style, color) + "\n")

    width = 92
    title = f"Nino {report['version']} doctor"
    out.write(paint(title, "bold", color) + "\n")
    out.write(paint("─" * len(title), "dim", color) + "\n")

    sysinfo = report["system"]
    distro = report["distro"]
    mem_total = sysinfo.get("memory_total_mb")
    mem_avail = sysinfo.get("memory_available_mb")
    flags = sysinfo.get("flags") or {}
    flag_text = ", ".join(name for name, present in flags.items() if present) or "none detected"
    put(
        "System",
        f"{distro['pretty_name']} (family={distro['family']}, package manager={distro['package_manager']})",
    )
    put("Kernel", f"{sysinfo['kernel']} · {sysinfo['machine']}")
    put("CPU", f"{sysinfo['cpu']} · {sysinfo['physical_cores']} physical / {sysinfo['logical_cores']} logical cores")
    put("CPU flags", flag_text)
    if mem_total is not None and mem_avail is not None:
        put("Memory", f"{_mib_to_human(mem_avail)} available of {_mib_to_human(mem_total)}")
    tools = ", ".join(distro.get("tools") or []) or "none"
    put("Tools", tools)
    settings = report["settings"]
    endpoint = report["runtime"].get("endpoint")
    if endpoint:
        put("Endpoint", str(endpoint))
    put(
        "Settings",
        f"threads={settings['threads']} · ctx={settings['ctx_size']} · max_tokens={settings['max_tokens']} · temp={settings['temperature']}",
    )
    out.write("\n")

    model = report["model"]
    if model.get("ok"):
        details = ", ".join(
            part
            for part in (
                model.get("size_human"),
                model.get("quant"),
                model.get("architecture"),
                f"ctx {model.get('context_length')}" if model.get("context_length") else None,
            )
            if part
        )
        status_line("Model", True, f"{model['name']} ({details})")
        out.write(" " * 11 + paint(str(model["path"]), "dim", color) + "\n")
        for ignored in model.get("ignored") or []:
            out.write(" " * 11 + paint(f"ignored non-text file: {ignored}", "dim", color) + "\n")
    else:
        status_line("Model", False, str(model.get("error") or "not found"))

    runtime = report["runtime"]
    if runtime.get("ok") and runtime.get("mode") == "external":
        status_line("Runtime", True, f"external endpoint ({runtime.get('endpoint')})")
    elif runtime.get("ok"):
        ver = runtime.get("version_output") or runtime.get("bundle_version") or "llama-server"
        status_line("Runtime", True, f"{runtime.get('source')}: {ver}")
        out.write(" " * 11 + paint(str(runtime.get("path")), "dim", color) + "\n")
    else:
        status_line("Runtime", False, str(runtime.get("error") or "not found"))

    test = report.get("test")
    if test is not None:
        out.write("\n")
        if test.get("ok"):
            speed = test.get("predicted_per_second")
            timings = f"startup {test.get('startup_s')}s + generate {test.get('generation_s')}s"
            if speed:
                timings += f" · {speed} tok/s"
            status_line("Test", True, f"model replied {test.get('reply')!r} ({timings})")
        else:
            status_line("Test", False, str(test.get("error") or "failed"))

    out.write("\n")
    if report.get("ok"):
        out.write(paint("All checks passed. Nino is ready.", "green", color) + "\n")
    else:
        failed = [check["name"] for check in report.get("checks", []) if not check["ok"]]
        out.write(paint("Problems: " + ", ".join(failed), "red", color) + "\n")

    out.flush()
