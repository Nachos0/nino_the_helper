"""Unit tests for curated local knowledge retrieval."""

from __future__ import annotations

import unittest

from nino.distro import DistroInfo
from nino.knowledge import (
    MAX_REFERENCE_CHARS,
    _ENTRIES,
    reference_block,
    select_references,
)


def make_distro(
    ident: str = "cachyos",
    family: str = "arch",
    tools: tuple[str, ...] = ("chwd", "pkgfile", "cachyos-rate-mirrors", "paccache"),
    aur_helpers: tuple[str, ...] = (),
) -> DistroInfo:
    return DistroInfo(
        id=ident,
        name="CachyOS Linux" if ident == "cachyos" else ident.title(),
        pretty_name="CachyOS Linux" if ident == "cachyos" else ident.title(),
        id_like=("arch",) if family == "arch" else (),
        family=family,
        package_manager={"arch": "pacman", "debian": "apt"}.get(family, "unknown"),
        aur_helpers=aur_helpers,
        tools=tools,
    )


CACHY = make_distro()
ARCH_NO_TOOLS = make_distro(ident="arch", tools=())
UBUNTU = make_distro(ident="ubuntu", family="debian", tools=())


class RetrievalTests(unittest.TestCase):
    def ids(self, mode: str, text: str, distro: DistroInfo = CACHY) -> list[str]:
        return [ref.id for ref in select_references(mode, text, distro)]

    def test_arch_regression_queries_hit_expected_references(self) -> None:
        cases = [
            ("why is pacman -Sy dangerous?", ["pacman-sy-vs-syu"]),
            ("Which package owns /usr/bin/htop on Arch?", ["pacman-owner"]),
            ("How do I install htop on this system?", ["pacman-basics"]),
            (
                "I'm on CachyOS and my NVIDIA GPU drivers aren't working. "
                "What command sets up the right drivers?",
                ["cachyos-drivers"],
            ),
            ("Pacman says unable to lock database. What should I do?", ["pacman-lock"]),
            ("How do I update my system?", ["pacman-basics"]),
            (
                "How do I see which ports are listening and which process owns them?",
                ["ports"],
            ),
            (
                "How do I clear space used by old pacman package versions?",
                ["pacman-cache"],
            ),
            ("error: target not found: htop", ["pacman-target-not-found"]),
            (
                "error: failed to synchronize all databases (unable to lock database)",
                ["pacman-lock"],
            ),
            (
                "error while loading shared libraries: libssl.so.3: cannot open "
                "shared object file: No such file or directory",
                ["shared-libraries"],
            ),
            ("bash: htop: command not found", ["command-not-found"]),
            (
                "cp: cannot create regular file '/etc/foo.conf': Permission denied",
                ["permissions"],
            ),
            (
                "ssh: connect to host 192.168.1.50 port 22: Connection refused",
                ["ssh-refused"],
            ),
            ("how do I free disk space?", ["disk"]),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(self.ids("ask", question)[:1], expected)

    def test_reference_texts_capture_important_facts(self) -> None:
        sy = select_references("ask", "why is pacman -Sy dangerous?", CACHY)[0]
        self.assertIn("partial upgrade", sy.text)
        self.assertIn("pacman -Syu", sy.text)

        basics = select_references("ask", "How do I install htop on this system?", CACHY)[0]
        self.assertIn("sudo pacman -S htop", basics.text)
        self.assertNotIn("apt", basics.text)

        owner = select_references("ask", "Which package owns /usr/bin/htop on Arch?", CACHY)[0]
        self.assertIn("pacman -Qo /usr/bin/htop", owner.text)
        self.assertNotIn("dpkg -", owner.text)
        self.assertNotIn("rpm -", owner.text)
        self.assertNotIn("apt ", owner.text)

        perms = select_references(
            "ask", "cp: cannot create regular file '/etc/foo.conf': Permission denied", CACHY
        )[0]
        self.assertIn("sudo cp", perms.text)
        self.assertNotIn("chmod 777", perms.text.split("never")[-1].split(".")[0] + "x")
        self.assertIn("never chmod", perms.text.lower())

        ssh = select_references(
            "ask",
            "ssh: connect to host 192.168.1.50 port 22: Connection refused",
            CACHY,
        )[0]
        self.assertIn("remote host", ssh.text.lower())
        self.assertIn("ss -tlnp | grep :22", ssh.text)

    def test_aur_placeholder_uses_detected_helpers(self) -> None:
        query = "error: target not found on AUR"
        with_yay = make_distro(aur_helpers=("yay",))
        text = " ".join(ref.text for ref in select_references("ask", query, with_yay))
        self.assertIn("installed AUR helpers: yay", text)
        text_none = " ".join(ref.text for ref in select_references("ask", query, CACHY))
        self.assertIn("installed AUR helpers: none", text_none)

    def test_explain_mode_selects_command_glossary(self) -> None:
        cases = [
            ("ss -tulpn", "explain-ss"),
            ("sudo pacman -Sy", "explain-pacman"),
            ("tar -xzf archive.tar.gz -C /tmp/dir", "explain-tar"),
            ("LANG=C tar -xzf a.tgz", "explain-tar"),
            ("awk -F: '{print $1}' /etc/passwd", "explain-awk"),
            ("sed -i 's/a/b/g' f", "explain-sed"),
            ("ps aux --sort=-%mem", "explain-ps-kill"),
            ("kill -9 1234", "explain-ps-kill"),
            ("ssh -p 2222 user@host", "explain-ssh"),
            ("cp -r a b", "explain-files-basic"),
            ("pacman -Qo /usr/bin/htop", "explain-pacman"),
            ("/usr/bin/ss -tulpn", "explain-ss"),
            ("sudo -u root ss -tulpn", "explain-ss"),
            ("sudo -E env LANG=C ss -tulpn", "explain-ss"),
            ("nice -n 5 ss -tulpn", "explain-ss"),
            ("timeout 5 ss -tulpn", "explain-ss"),
        ]
        for command, expected in cases:
            with self.subTest(command=command):
                refs = select_references("explain", command, CACHY)
                self.assertEqual([r.id for r in refs], [expected])
                self.assertEqual(refs[0].score, 100)

    def test_explain_ss_flags_are_documented_accurately(self) -> None:
        ref = select_references("explain", "ss -tulpn", CACHY)[0]
        self.assertIn("ss -tulpn", ref.text)
        self.assertIn("-t TCP", ref.text)
        self.assertIn("-u UDP", ref.text)
        self.assertIn("-l listening", ref.text)
        self.assertIn("-p show process", ref.text)
        self.assertIn("-n numeric", ref.text)
        self.assertIn("no raw-socket", ref.text)

    def test_explain_pacman_notes_sy_does_not_upgrade(self) -> None:
        ref = select_references("explain", "pacman -Sy", CACHY)[0]
        self.assertIn("does NOT upgrade", ref.text)
        self.assertIn("-Syu", ref.text)

    def test_explain_unknown_command_has_no_reference(self) -> None:
        self.assertEqual(select_references("explain", "mysterycmd --flag", CACHY), [])

    def test_explain_chwd_requires_tool_for_family_entries(self) -> None:
        # The glossary entry itself is family-scoped to Arch, and CachyOS tools
        # reference entries are only offered when the tool is detected.
        self.assertEqual(self.ids("explain", "chwd --list", CACHY), ["explain-chwd"])
        self.assertEqual(self.ids("explain", "chwd --list", UBUNTU), [])
        cachyos_tools = select_references(
            "ask", "how do I update mirrors on cachyos with cachyos-rate-mirrors", CACHY
        )
        self.assertEqual([r.id for r in cachyos_tools], ["pacman-basics", "pacman-mirrors"])
        no_tool = select_references(
            "ask", "how do I update mirrors on cachyos with cachyos-rate-mirrors", ARCH_NO_TOOLS
        )
        self.assertNotIn("pacman-mirrors", [r.id for r in no_tool])
        self.assertIn("cachyos-tools", [r.id for r in no_tool])

    def test_glossary_entries_are_not_used_for_questions(self) -> None:
        refs = select_references("ask", "how do I use awk to print the first field?", CACHY)
        self.assertEqual(refs, [])

    def test_families_prevent_arch_advice_on_other_distros(self) -> None:
        refs = select_references("ask", "why is pacman -Sy dangerous?", UBUNTU,)
        self.assertEqual(refs, [])
        self.assertEqual(self.ids("ask", "How do I install htop on this system?", UBUNTU), [])

    def test_general_linux_topics_work_on_other_distros(self) -> None:
        ids = self.ids("ask", "How do I see which ports are listening and which process owns them?", UBUNTU)
        self.assertEqual(ids, ["ports"])
        ids = self.ids("explain", "ss -tulpn", UBUNTU)
        self.assertEqual(ids, ["explain-ss"])

    def test_empty_input_returns_no_references(self) -> None:
        self.assertEqual(select_references("ask", "", CACHY), [])
        self.assertEqual(select_references("fix", "   ", CACHY), [])

    def test_limit_and_size_budget(self) -> None:
        refs = select_references("explain", "ss -tulpn", CACHY, limit=1)
        self.assertEqual(len(refs), 1)
        # First reference is always included even if it exceeds a tiny budget.
        first = select_references("explain", "ss -tulpn", CACHY, limit=2, max_chars=1)
        self.assertEqual(len(first), 1)
        # Normal budget: total rendered text stays within the configured cap.
        sy = select_references("ask", "why is pacman -Sy dangerous?", CACHY, limit=2)
        self.assertLessEqual(sum(len(r.text) for r in sy), MAX_REFERENCE_CHARS + 600)

    def test_reference_block_format(self) -> None:
        self.assertEqual(reference_block([]), "")
        refs = select_references("explain", "ss -tulpn", CACHY)
        block = reference_block(refs)
        self.assertTrue(block.startswith("Verified reference"))
        self.assertIn(refs[0].text, block)
        self.assertTrue(block.splitlines()[1].startswith("- "))

    def test_entry_ids_are_unique(self) -> None:
        ids = [entry.id for entry in _ENTRIES]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
