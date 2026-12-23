"""Tiny helpers for detecting CPU and memory resources without extra tools."""

from __future__ import annotations

import os
from pathlib import Path


def logical_cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def physical_cores() -> int:
    """Return the number of online physical cores, falling back to logical CPUs."""
    base = Path("/sys/devices/system/cpu")
    pairs: set[tuple[str, str]] = set()
    try:
        for cpu in base.glob("cpu[0-9]*"):
            topology = cpu / "topology"
            try:
                online = (cpu / "online").read_text().strip()
                if online == "0":
                    continue
                package = (topology / "physical_package_id").read_text().strip()
                core = (topology / "core_id").read_text().strip()
            except OSError:
                continue
            pairs.add((package, core))
    except OSError:
        pass
    if not pairs:
        return logical_cores()
    return max(1, min(len(pairs), logical_cores()))


def default_threads() -> int:
    """Use physical cores (no SMT oversubscription); this is fastest on CPU inference."""
    return max(1, min(physical_cores(), logical_cores()))


def memory_info_mb() -> tuple[int, int] | None:
    """Return (available_mb, total_mb) from /proc/meminfo, or None."""
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
    except OSError:
        return None
    values: dict[str, int] = {}
    for line in lines:
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) // 1024
    if "MemTotal" not in values:
        return None
    return values.get("MemAvailable", values["MemTotal"]), values["MemTotal"]
