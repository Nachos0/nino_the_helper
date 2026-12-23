"""Linux distribution detection with first-class Arch/CachyOS awareness."""

from __future__ import annotations

import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

OS_RELEASE_PATH = "/etc/os-release"

_ARCH_IDS = {
    "arch",
    "cachyos",
    "endeavouros",
    "manjaro",
    "garuda",
    "artix",
    "arcolinux",
}
_DEBIAN_IDS = {"debian", "ubuntu", "linuxmint", "pop", "elementary", "kali", "devuan"}
_FEDORA_IDS = {"fedora", "rhel", "centos", "rocky", "almalinux", "ol"}
_SUSE_IDS = {"opensuse", "opensuse-leap", "opensuse-tumbleweed", "sles", "suse"}
_ALPINE_IDS = {"alpine"}
_VOID_IDS = {"void"}
_GENTOO_IDS = {"gentoo"}

_FAMILY_BY_ID = {
    **{i: "arch" for i in _ARCH_IDS},
    **{i: "debian" for i in _DEBIAN_IDS},
    **{i: "fedora" for i in _FEDORA_IDS},
    **{i: "suse" for i in _SUSE_IDS},
    **{i: "alpine" for i in _ALPINE_IDS},
    **{i: "void" for i in _VOID_IDS},
    **{i: "gentoo" for i in _GENTOO_IDS},
}

# Commands that are useful for a distro-aware assistant. Only names are checked.
TOOLS = (
    "chwd",
    "pkgfile",
    "cachyos-rate-mirrors",
    "reflector",
    "paru",
    "yay",
    "paccache",
    "flatpak",
    "ufw",
    "firewall-cmd",
)

AUR_HELPERS = ("paru", "yay")


@dataclass(frozen=True)
class DistroInfo:
    id: str
    name: str
    pretty_name: str
    id_like: tuple[str, ...]
    family: str
    package_manager: str
    aur_helpers: tuple[str, ...]
    tools: tuple[str, ...]
    source: str = OS_RELEASE_PATH

    @property
    def is_arch(self) -> bool:
        return self.family == "arch"

    @property
    def is_cachyos(self) -> bool:
        return self.id == "cachyos"

    @property
    def label(self) -> str:
        if self.family == "arch":
            return f"{self.pretty_name} (Arch)"
        return self.pretty_name

    @property
    def short_name(self) -> str:
        return self.name or self.pretty_name or self.id or "Linux"

    def has_tool(self, name: str) -> bool:
        return name in self.tools

    @property
    def update_cmd(self) -> str:
        return {
            "arch": "sudo pacman -Syu",
            "debian": "sudo apt update && sudo apt full-upgrade",
            "fedora": "sudo dnf upgrade --refresh",
            "suse": "sudo zypper refresh && sudo zypper update",
            "alpine": "sudo apk update && sudo apk upgrade",
            "void": "sudo xbps-install -Su",
            "gentoo": "sudo emerge --sync && sudo emerge -avuDN @world",
        }.get(self.family, "use the system package manager")

    @property
    def install_cmd(self) -> str:
        return {
            "arch": "sudo pacman -S <pkg>",
            "debian": "sudo apt install <pkg>",
            "fedora": "sudo dnf install <pkg>",
            "suse": "sudo zypper install <pkg>",
            "alpine": "sudo apk add <pkg>",
            "void": "sudo xbps-install <pkg>",
            "gentoo": "sudo emerge -a <pkg>",
        }.get(self.family, "use the system package manager")

    @property
    def remove_cmd(self) -> str:
        return {
            "arch": "sudo pacman -Rns <pkg>",
            "debian": "sudo apt remove <pkg>",
            "fedora": "sudo dnf remove <pkg>",
            "suse": "sudo zypper remove <pkg>",
            "alpine": "sudo apk del <pkg>",
            "void": "sudo xbps-remove -R <pkg>",
            "gentoo": "sudo emerge -C <pkg>",
        }.get(self.family, "use the system package manager")

    @property
    def search_cmd(self) -> str:
        return {
            "arch": "pacman -Ss <term>",
            "debian": "apt search <term>",
            "fedora": "dnf search <term>",
            "suse": "zypper search <term>",
            "alpine": "apk search <term>",
            "void": "xbps-query -Rs <term>",
            "gentoo": "emerge --search <term>",
        }.get(self.family, "use the system package manager")

    def prompt_context(self) -> str:
        """Compact, factual context block used in the model prompt."""
        parts = [f"Distro: {self.pretty_name} (family={self.family}, pkg manager={self.package_manager})."]
        if self.is_arch:
            tools = ", ".join(self.tools) if self.tools else "none"
            aur = ", ".join(self.aur_helpers) if self.aur_helpers else "none"
            parts.append(f"Installed tools: {tools}. AUR helpers: {aur}.")
        elif self.family != "unknown":
            parts.append(f"Update: {self.update_cmd}; install: {self.install_cmd}.")
        return " ".join(parts)


def _parse_os_release(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        try:
            parsed = shlex.split(value)
            values[key] = parsed[0] if parsed else ""
        except ValueError:
            values[key] = value.strip("\"'")
    return values


def _family_for(values: dict[str, str]) -> str:
    ident = values.get("ID", "").strip().lower()
    if ident in _FAMILY_BY_ID:
        return _FAMILY_BY_ID[ident]
    tokens = [
        token.strip().lower()
        for token in values.get("ID_LIKE", "").replace(",", " ").split()
    ]
    for token in tokens:
        if token in _FAMILY_BY_ID:
            return _FAMILY_BY_ID[token]
    return "unknown"


def _package_manager(family: str, ident: str) -> str:
    mapping = {
        "arch": "pacman",
        "debian": "apt",
        "fedora": "dnf",
        "suse": "zypper",
        "alpine": "apk",
        "void": "xbps",
        "gentoo": "portage",
    }
    return mapping.get(family, "unknown")


def detect_distro(
    path: str | Path = OS_RELEASE_PATH,
    *,
    which: Callable[[str], str | None] = shutil.which,
    tools: Iterable[str] = TOOLS,
) -> DistroInfo:
    """Detect the running distro. Never executes external commands."""
    source = str(path)
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        values = _parse_os_release(text)
    except OSError:
        values = {}

    ident = values.get("ID", "").strip().lower() or "unknown"
    family = _family_for(values)
    name = values.get("NAME", "").strip() or ident
    pretty = values.get("PRETTY_NAME", "").strip() or name
    id_like = tuple(
        token.strip().lower()
        for token in values.get("ID_LIKE", "").replace(",", " ").split()
        if token.strip()
    )

    available: list[str] = []
    for tool in tools:
        if which(tool):
            available.append(tool)

    return DistroInfo(
        id=ident,
        name=name,
        pretty_name=pretty,
        id_like=id_like,
        family=family,
        package_manager=_package_manager(family, ident),
        aur_helpers=tuple(t for t in AUR_HELPERS if t in available),
        tools=tuple(available),
        source=source,
    )
