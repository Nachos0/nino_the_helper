#!/usr/bin/env python3
"""Fetch and vendor the official llama.cpp Linux x86_64 runtime subset.

Nino only needs `llama-server`, its shared libraries, and the license from the
official llama.cpp release archive. The bundled copy lives in
`vendor/llama.cpp/`; no compiler or system llama.cpp install is required.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "vendor" / "llama.cpp"
DEFAULT_TAG = "b13660"
URL_TEMPLATE = (
    "https://github.com/ggml-org/llama.cpp/releases/download/{tag}/"
    "llama-{tag}-bin-ubuntu-x64.tar.gz"
)


def release_url(tag: str) -> str:
    return URL_TEMPLATE.format(tag=tag)


def _allowed_member(base: str) -> bool:
    return (
        base in {"llama-server", "LICENSE", "VERSION"}
        or (base.startswith("lib") and ".so" in base)
    )


def extract_runtime(
    archive: Path,
    dest: Path,
    *,
    tag: str = DEFAULT_TAG,
    source_url: str = "",
    archive_sha256: str = "",
) -> list[str]:
    """Extract only the runtime subset from a release tarball into dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging: Path | None = Path(
        tempfile.mkdtemp(prefix=".llama-runtime-", dir=str(dest.parent))
    )
    installed: list[str] = []
    try:
        with tarfile.open(archive, "r:*") as tar:
            for member in tar.getmembers():
                clean = member.name.lstrip("./")
                if not clean or ".." in Path(clean).parts:
                    continue
                base = os.path.basename(clean)
                if not base or not _allowed_member(base):
                    continue
                target = staging / base
                if target.exists() or target.is_symlink():
                    continue
                if member.issym():
                    link = os.path.basename(member.linkname.rstrip("/"))
                    if not link or link in {"..", "."}:
                        continue
                    os.symlink(link, target)
                    installed.append(base)
                elif member.isfile():
                    source = tar.extractfile(member)
                    if source is None:
                        continue
                    with source, open(target, "wb") as handle:
                        shutil.copyfileobj(source, handle)
                    os.chmod(target, member.mode & 0o777 or 0o644)
                    installed.append(base)
        if (staging / "llama-server").is_file():
            os.chmod(staging / "llama-server", os.stat(staging / "llama-server").st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            version_text = (
                f"llama.cpp build {tag} (official Linux x86_64 release)\n"
                f"Source: {source_url or release_url(tag)}\n"
                + (f"Archive sha256: {archive_sha256}\n" if archive_sha256 else "")
            )
            (staging / "VERSION").write_text(version_text, encoding="utf-8")
            installed.append("VERSION")
        else:
            raise RuntimeError("llama-server was not found in the archive")

        if dest.exists():
            shutil.rmtree(dest)
        os.replace(staging, dest)
        staging = None  # moved; do not clean up in finally
        return sorted(set(installed))
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def download_archive(tag: str, target: Path) -> tuple[str, str]:
    url = release_url(tag)
    print(f"Downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "nino-runtime-fetch"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=120) as response, open(target, "wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total and sys.stderr.isatty():
                    pct = done * 100 // total
                    sys.stderr.write(f"\r  {done // (1024 * 1024)} MiB / {total // (1024 * 1024)} MiB ({pct}%)")
                    sys.stderr.flush()
            if total and sys.stderr.isatty():
                sys.stderr.write("\n")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Download failed: HTTP {exc.code} for {url}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"Download failed: {exc}\nCheck network access or pass --archive PATH.") from exc
    return digest.hexdigest(), url


def verify_runtime(dest: Path) -> bool:
    server = dest / "llama-server"
    try:
        completed = subprocess.run(
            [str(server), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"Runtime check failed: {exc}", file=sys.stderr)
        return False
    if completed.returncode != 0:
        print(
            f"Runtime check failed (exit {completed.returncode}):\n"
            + ((completed.stdout or "") + (completed.stderr or "")).strip()[-1000:],
            file=sys.stderr,
        )
        return False
    first = next(
        iter(((completed.stdout or "") + (completed.stderr or "")).strip().splitlines()),
        "",
    )
    print(f"Runtime ready: {server}")
    if first:
        print(f"  {first[:160]}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=DEFAULT_TAG, help=f"llama.cpp release tag (default: {DEFAULT_TAG})")
    parser.add_argument("--dest", default=str(DEFAULT_DEST), help="destination directory")
    parser.add_argument("--archive", help="use a local .tar.gz release archive instead of downloading")
    parser.add_argument("--force", action="store_true", help="replace an existing runtime")
    parser.add_argument("--no-verify", action="store_true", help="skip the llama-server --version check")
    args = parser.parse_args(argv)

    dest = Path(args.dest).expanduser()
    if (dest / "llama-server").is_file() and not args.force:
        print(f"Runtime already present at {dest} (use --force to replace)")
        if not args.no_verify:
            return 0 if verify_runtime(dest) else 1
        return 0

    tmp_path: Path | None = None
    archive_path: Path
    sha = ""
    source_url = ""
    try:
        if args.archive:
            archive_path = Path(args.archive).expanduser()
            if not archive_path.is_file():
                parser.error(f"archive not found: {archive_path}")
            sha = hashlib.sha256(archive_path.read_bytes()).hexdigest()
            source_url = args.archive
        else:
            fd, name = tempfile.mkstemp(prefix="nino-llama-", suffix=".tar.gz")
            os.close(fd)
            tmp_path = Path(name)
            archive_path = tmp_path
            sha, source_url = download_archive(args.tag, archive_path)
        print(f"Extracting runtime subset into {dest} ...")
        try:
            installed = extract_runtime(
                archive_path, dest, tag=args.tag, source_url=source_url, archive_sha256=sha
            )
        except (tarfile.TarError, OSError, RuntimeError) as exc:
            print(f"Extraction failed: {exc}", file=sys.stderr)
            return 1
        print(f"Installed {len(installed)} files: llama-server, libs, LICENSE, VERSION")
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    if not args.no_verify:
        return 0 if verify_runtime(dest) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
