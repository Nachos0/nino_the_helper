"""Unit tests for distro detection and distro-aware command metadata."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from nino.distro import DistroInfo, _family_for, _parse_os_release, detect_distro


def _fake_which(*names: str):
    wanted = set(names)
    return lambda name: f"/usr/bin/{name}" if name in wanted else None


class OsReleaseTests(unittest.TestCase):
    def test_parse_os_release_handles_quotes_comments_and_blanks(self) -> None:
        values = _parse_os_release(
            '# comment\nNAME="CachyOS Linux"\nID=cachyos\nID_LIKE="arch"\n\n'
            "PRETTY_NAME='CachyOS Linux'\nEMPTY=\nBADLINE\n"
        )
        self.assertEqual(values["NAME"], "CachyOS Linux")
        self.assertEqual(values["ID"], "cachyos")
        self.assertEqual(values["ID_LIKE"], "arch")
        self.assertEqual(values["PRETTY_NAME"], "CachyOS Linux")
        self.assertEqual(values["EMPTY"], "")

    def test_family_priority(self) -> None:
        self.assertEqual(_family_for({"ID": "cachyos", "ID_LIKE": "arch"}), "arch")
        self.assertEqual(_family_for({"ID": "endeavouros"}), "arch")
        self.assertEqual(_family_for({"ID": "linuxmint", "ID_LIKE": "ubuntu debian"}), "debian")
        self.assertEqual(_family_for({"ID": "my-distro", "ID_LIKE": "arch"}), "arch")
        self.assertEqual(_family_for({"ID": "weird"}), "unknown")


class DetectDistroTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="nino-distro-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, text: str) -> Path:
        path = self.tmp / "os-release"
        path.write_text(text, encoding="utf-8")
        return path

    def test_cachyos_detection(self) -> None:
        path = self.write(
            'NAME="CachyOS Linux"\nPRETTY_NAME="CachyOS Linux"\n'
            'ID=cachyos\nID_LIKE=arch\n'
        )
        info = detect_distro(path, which=_fake_which("chwd", "pkgfile", "cachyos-rate-mirrors", "paccache", "yay"))
        self.assertEqual(info.id, "cachyos")
        self.assertEqual(info.family, "arch")
        self.assertEqual(info.package_manager, "pacman")
        self.assertTrue(info.is_arch)
        self.assertTrue(info.is_cachyos)
        self.assertEqual(info.label, "CachyOS Linux (Arch)")
        self.assertEqual(info.short_name, "CachyOS Linux")
        self.assertEqual(info.update_cmd, "sudo pacman -Syu")
        self.assertEqual(info.install_cmd, "sudo pacman -S <pkg>")
        self.assertEqual(info.remove_cmd, "sudo pacman -Rns <pkg>")
        self.assertEqual(info.search_cmd, "pacman -Ss <term>")
        self.assertEqual(
            info.tools, ("chwd", "pkgfile", "cachyos-rate-mirrors", "yay", "paccache")
        )
        self.assertEqual(info.aur_helpers, ("yay",))
        self.assertTrue(info.has_tool("chwd"))
        self.assertFalse(info.has_tool("paru"))
        self.assertEqual(info.source, str(path))
        context = info.prompt_context()
        self.assertIn("Distro: CachyOS Linux", context)
        self.assertIn("family=arch", context)
        self.assertIn("pkg manager=pacman", context)
        self.assertIn("chwd", context)
        self.assertIn("AUR helpers: yay", context)

    def test_arch_linux_without_tools(self) -> None:
        path = self.write('NAME="Arch Linux"\nPRETTY_NAME="Arch Linux"\nID=arch\n')
        info = detect_distro(path, which=_fake_which())
        self.assertEqual(info.family, "arch")
        self.assertTrue(info.is_arch)
        self.assertFalse(info.is_cachyos)
        self.assertEqual(info.label, "Arch Linux (Arch)")
        self.assertEqual(info.aur_helpers, ())
        self.assertEqual(info.tools, ())
        self.assertIn("Installed tools: none", info.prompt_context())
        self.assertIn("AUR helpers: none", info.prompt_context())
        self.assertEqual(info.id_like, ())

    def test_debian_family(self) -> None:
        path = self.write(
            'NAME="Ubuntu"\nPRETTY_NAME="Ubuntu 24.04.1 LTS"\nID=ubuntu\nID_LIKE=debian\n'
        )
        info = detect_distro(path, which=_fake_which("ufw"))
        self.assertEqual(info.family, "debian")
        self.assertEqual(info.package_manager, "apt")
        self.assertFalse(info.is_arch)
        self.assertEqual(info.id_like, ("debian",))
        self.assertEqual(info.update_cmd, "sudo apt update && sudo apt full-upgrade")
        self.assertEqual(info.install_cmd, "sudo apt install <pkg>")
        self.assertEqual(info.aur_helpers, ())
        context = info.prompt_context()
        self.assertIn("Distro: Ubuntu 24.04.1 LTS", context)
        self.assertIn("Update: sudo apt update", context)
        self.assertNotIn("AUR", context)

    def test_other_families(self) -> None:
        cases = {
            "fedora": ("fedora", "dnf"),
            "rocky": ("fedora", "dnf"),
            "opensuse-tumbleweed": ("suse", "zypper"),
            "alpine": ("alpine", "apk"),
            "void": ("void", "xbps"),
            "gentoo": ("gentoo", "portage"),
        }
        for ident, (family, manager) in cases.items():
            with self.subTest(ident=ident):
                path = self.write(f'ID="{ident}"\nNAME="{ident.title()}"\n')
                info = detect_distro(path, which=_fake_which())
                self.assertEqual(info.family, family)
                self.assertEqual(info.package_manager, manager)
                self.assertNotEqual(info.update_cmd, "use the system package manager")
                self.assertNotEqual(info.install_cmd, "use the system package manager")

    def test_missing_or_unknown_os_release(self) -> None:
        info = detect_distro(self.tmp / "does-not-exist", which=_fake_which())
        self.assertEqual(info.id, "unknown")
        self.assertEqual(info.family, "unknown")
        self.assertEqual(info.package_manager, "unknown")
        self.assertFalse(info.is_arch)
        self.assertEqual(info.label, "unknown")
        self.assertEqual(info.short_name, "unknown")
        self.assertIn(info.update_cmd, {"use the system package manager"})

        path = self.write('ID="some-new-distro"\nNAME="New Distro"\n')
        info = detect_distro(path, which=_fake_which())
        self.assertEqual(info.family, "unknown")
        self.assertEqual(info.pretty_name, "New Distro")

    def test_live_detection_returns_distro_info(self) -> None:
        info = detect_distro()
        self.assertIsInstance(info, DistroInfo)
        self.assertTrue(info.id)
        self.assertTrue(info.pretty_name)
        self.assertIn(info.family, {"arch", "debian", "fedora", "suse", "alpine", "void", "gentoo", "unknown"})


if __name__ == "__main__":
    unittest.main()
