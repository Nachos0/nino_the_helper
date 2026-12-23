"""Curated, local Linux knowledge used to ground the small local model.

This is deliberately not a database or a retrieval framework: just a small set
of verified Arch/CachyOS and general Linux facts, matched with regexes. Keeping
the relevant facts in the prompt dramatically improves the accuracy of a 2B
model and lets us keep the prompt short.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .distro import DistroInfo

# Keep the prompt small: at most this many characters of retrieved reference.
MAX_REFERENCE_CHARS = 1000


@dataclass(frozen=True)
class Reference:
    id: str
    text: str
    score: int = 0


@dataclass(frozen=True)
class _Entry:
    id: str
    text: str
    rules: tuple[tuple[re.Pattern[str], int], ...] = ()
    commands: tuple[str, ...] = ()
    families: tuple[str, ...] = ()
    requires_tool: str | None = None


def _compile(rules: tuple[tuple[str, int], ...]) -> tuple[tuple[re.Pattern[str], int], ...]:
    return tuple((re.compile(pattern, re.IGNORECASE), weight) for pattern, weight in rules)


def _entry(
    ident: str,
    text: str,
    rules: tuple[tuple[str, int], ...] = (),
    *,
    commands: tuple[str, ...] = (),
    families: tuple[str, ...] = (),
    requires_tool: str | None = None,
) -> _Entry:
    return _Entry(
        id=ident,
        text=" ".join(text.split()),
        rules=_compile(rules),
        commands=commands,
        families=families,
        requires_tool=requires_tool,
    )


_ARCH = ("arch",)

_ENTRIES: tuple[_Entry, ...] = (
    # ------------------------------------------------------------------ Arch
    _entry(
        "pacman-basics",
        "pacman (Arch/CachyOS official repos): install `sudo pacman -S PKG` (e.g. `sudo pacman -S htop`); "
        "update `sudo pacman -Syu` (never -Sy alone: partial upgrade); search `pacman -Ss TERM`; "
        "info `pacman -Qi PKG`; remove `sudo pacman -Rns PKG`; orphans `pacman -Qtdq`; cache `sudo paccache -r`.",
        (
            (r"\bpacman\b", 2),
            (r"\binstall(ing|ed)?\b", 5),
            (r"\buninstall(ing)?\b", 5),
            (r"\breinstall\b", 5),
            (r"\b(update|upgrade|upgrading)\b", 4),
            (r"\bremove|removing\b", 4),
            (r"\bsearch(ing)?\b", 3),
            (r"\bpackages?\b", 3),
            (r"\brepo(s|sitories)?\b|\bofficial\b", 3),
            (r"\bcachyos\b", 1),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-sy-vs-syu",
        "`pacman -Sy` only refreshes the package databases; it does not upgrade installed packages "
        "and causes unsupported partial upgrades on Arch/CachyOS. Refresh and upgrade together with "
        "`sudo pacman -Syu`.",
        (
            (r"-sy\b", 8),
            (r"-syu\b", 5),
            (r"partial[- ]upgrade", 8),
            (r"difference between", 4),
            (r"\bwhat does\b.*\bdo\b", 2),
            (r"\brefresh\b.*\bdatabase", 3),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-owner",
        "Installed file owner: `pacman -Qo /usr/bin/htop` (argument must be a path, not bare `htop`). "
        "Repo file/command: `sudo pacman -Fy` once, then `pacman -F NAME` (or `pkgfile -b NAME` after "
        "`sudo pkgfile -u`). Never dpkg/rpm.",
        (
            (r"which\s+(arch\s+|cachyos\s+)?package\s+owns", 9),
            (r"what\s+(arch\s+|cachyos\s+)?package\s+owns", 9),
            (r"package\s+owns\b", 8),
            (r"\bowns?\s+(the\s+)?(file|binary|command|/[\w./-]+)", 7),
            (r"which\s+package\s+(contains|provides|has|includes)", 8),
            (r"what\s+package\s+(contains|provides|has|includes)", 8),
            (r"belongs?\s+to\s+(which|what)\s+package", 8),
            (r"\bfile\s+owner\b|\bpackage\s+owner\b|\bpackage\s+for\s+(a\s+)?file\b", 6),
            (r"\bpacman\s+-qo\b|\bpacman\s+-f\b", 7),
            (r"/usr/(bin|lib|share|include)/[\w.+-]+", 2),
            (r"\bwhich\s+package\b", 5),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-files",
        "List files from a package: installed `pacman -Ql PKG`; from a repo `pacman -Fl PKG`; "
        "find which package owns an installed file with `pacman -Qo /path`.",
        (
            (r"list\s+(all\s+)?(the\s+)?files", 7),
            (r"what\s+files\s+.*(package|installed)", 7),
            (r"package\s+(contents|files)", 6),
            (r"\bpacman\s+-[q]?l\b|\bpacman\s+-fl\b", 8),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-cache",
        "Pacman cache: `sudo paccache -r` removes old cached versions, keeping the 3 newest per "
        "package (`-rk1` keeps 1); `pacman -Sc` removes uninstalled packages. Don't delete "
        "/var/cache/pacman/pkg blindly.",
        (
            (r"\bpaccache\b", 8),
            (r"\bpacman\b.*\b(cache|old versions?|package versions?)\b", 8),
            (r"\bold\b.*\bversions?\b", 5),
            (r"\bpacman\s+-s?c+\b", 7),
            (r"\bpackage\s+cache\b|\bpacman\s+cache\b", 7),
            (r"(clean|clear|free)\b.*\b(cache|space)\b", 2),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-orphans",
        "Orphaned packages (no longer required by anything): list with `pacman -Qtdq`; remove them "
        "with `sudo pacman -Rns $(pacman -Qtdq)` after reviewing the list.",
        (
            (r"\borphan(s|ed)?\b", 8),
            (r"\bunused\s+packages?\b", 6),
            (r"\bpacman\s+-qtdq\b", 9),
        ),
        families=_ARCH,
    ),
    _entry(
        "aur-helpers",
        "AUR packages are not in official repos. Installed AUR helpers: {aur}. If none installed, "
        "never suggest paru/yay or invent helper/package names; official packages use "
        "`sudo pacman -S PKG`.",
        (
            (r"\baur\b", 8),
            (r"\b(paru|yay)\b", 5),
            (r"\b(cachyos[- ]package[- ]installer)\b", 5),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-lock",
        "Pacman lock error: NEVER delete db.lck while pacman runs. First run `pgrep -a pacman` "
        "(read-only). Only if it prints nothing, remove the stale lock with "
        "`sudo rm /var/lib/pacman/db.lck`, then retry.",
        (
            (r"\bdb\.lck\b", 12),
            (r"unable to lock database", 12),
            (r"could not lock database", 11),
            (r"failed to synchronize all databases", 8),
            (r"\block(ed)?\s+database\b", 8),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-keyring",
        "Keyring/PGP errors: refresh keyrings and upgrade with "
        "`sudo pacman -Sy archlinux-keyring cachyos-keyring && sudo pacman -Su`, then rerun "
        "`sudo pacman -Syu` (cachyos-keyring for CachyOS; archlinux-keyring for Arch).",
        (
            (r"\bkeyring\b", 9),
            (r"invalid or corrupted package", 8),
            (r"\bpgp\b|\bgpg\b|unknown trust|marginal trust|signature.*(invalid|unknown)", 7),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-conflict",
        "File conflict: find the owner with `pacman -Qo /path`. If an old or AUR package owns the "
        "file, remove that package (`sudo pacman -Rns PKG`) and retry. Use `--overwrite` only when "
        "you know the file is safe to replace; never force-overwrite blindly.",
        (
            (r"conflicting files", 10),
            (r"exists in filesystem", 10),
            (r"failed to commit transaction", 6),
            (r"\bfile conflict\b", 9),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-target-not-found",
        "If pacman says target not found: search with `pacman -Ss TERM`, refresh/upgrade with "
        "`sudo pacman -Syu`, and check the exact package name. AUR packages are not in official "
        "repos; installed AUR helpers: {aur}.",
        (
            (r"target not found", 10),
            (r"could not find (or read )?(package|file)", 6),
            (r"package .* was not found|failed to prepare transaction", 4),
        ),
        families=_ARCH,
    ),
    _entry(
        "pacman-mirrors",
        "Repo sync/fetch failure: test connectivity with `ping -c 3 archlinux.org`; if online, "
        "refresh CachyOS mirrors with `sudo cachyos-rate-mirrors` (or reflector on Arch), then "
        "`sudo pacman -Syu`; check `/etc/pacman.d/mirrorlist`.",
        (
            (r"failed to synchronize all databases", 5),
            (r"failed retrieving file|could not resolve host|connection timed out", 6),
            (r"\bmirrors?\b", 5),
            (r"could not connect|network is unreachable", 5),
            (r"\b404\b.*\b(repo|mirror|package)", 4),
        ),
        families=_ARCH,
        requires_tool="cachyos-rate-mirrors",
    ),
    _entry(
        "cachyos-drivers",
        "CachyOS drivers: use `chwd`. `chwd --list` shows profiles; `sudo chwd -a` auto-detects "
        "hardware and installs matching GPU/kernel drivers; `sudo chwd -i PROFILE` installs one "
        "profile. Do not guess driver packages.",
        (
            (r"\bchwd\b", 10),
            (r"\bgpu\b|\bgraphics\b|\bvideo card\b", 7),
            (r"\bnvidia\b|\bamdgpu\b|\bradeon\b|\bmesa\b", 6),
            (r"\b(driver|drivers)\b", 4),
            (r"\bcachyos\b.*\b(install|setup|configure)\b.*\b(gpu|driver|graphics)\b", 8),
        ),
        families=_ARCH,
        requires_tool="chwd",
    ),
    _entry(
        "cachyos-tools",
        "CachyOS: `chwd` manages drivers, `cachyos-rate-mirrors` ranks mirrors, packages come from "
        "official pacman repos (`cachyos`, `cachyos-v3`, `cachyos-v4`); paru/yay are not preinstalled.",
        (
            (r"\bcachyos\b", 3),
        ),
        families=_ARCH,
    ),
    # --------------------------------------------------------------- General
    _entry(
        "services",
        "systemd: failed units `systemctl --failed`; status `systemctl status UNIT`; start now "
        "and at boot `sudo systemctl enable --now UNIT`; logs `journalctl -u UNIT -b -n 50 "
        "--no-pager`. The SSH server unit on Arch is `sshd.service`.",
        (
            (r"\bsystemd\b|\bsystemctl\b", 6),
            (r"\bservices?\b.*\b(failed|fail|start|stop|enable|disable|restart|status|boot|running)\b", 7),
            (r"\b(failed|enable|disable|restart)\b.*\bservices?\b", 7),
            (r"\bunit\b.*\bfailed\b|\bfailed\s+units?\b", 9),
            (r"\bdaemon\b", 3),
            (r"\bstart\b.*\bon\s+boot\b|\benable\b.*\bboot\b", 6),
        ),
    ),
    _entry(
        "ssh-refused",
        "'Connection refused' means the remote host replied but nothing is listening on that port. "
        "For SSH, the remote machine must run sshd: `sudo systemctl enable --now sshd` on THAT host "
        "(not here). Nino commands run locally, so use the local diagnostic `ss -tlnp | grep :22`.",
        (
            (r"connection refused", 10),
            (r"ssh: connect to host", 8),
            (r"\bport 22\b", 5),
            (r"\bsshd?\b.*\b(refused|not running|listen)", 6),
        ),
    ),
    _entry(
        "ssh-auth",
        "SSH publickey denied: test locally with `ssh -v user@host`; on the server `~/.ssh` must be "
        "700 and `~/.ssh/authorized_keys` 600, owned by the login user; check `PubkeyAuthentication "
        "yes` in `/etc/ssh/sshd_config` and restart `sudo systemctl restart sshd` after changes.",
        (
            (r"permission denied \(publickey", 11),
            (r"publickey|authorized_keys", 8),
            (r"\bssh\b.*\b(denied|key|login|password)\b", 5),
            (r"no supported authentication methods", 8),
        ),
    ),
    _entry(
        "ports",
        "Listening ports/processes: `ss -tulpn` (use `sudo ss -tulpn` to see all users' processes). "
        "Flags: -t TCP, -u UDP, -l listening, -p process, -n numeric ports; there is no raw-socket "
        "flag in `-tulpn` (-w is raw). Only add `| grep PORT` when the user names a specific port.",
        (
            (r"\bports?\b", 6),
            (r"\blisten(ing)?\b", 6),
            (r"\bsockets?\b", 4),
            (r"\bss\b|\bnetstat\b|\blsof\b", 5),
            (r"\bwhich\s+process\b|\bwhat\s+process\b", 4),
        ),
    ),
    _entry(
        "network",
        "Network: addresses `ip -br a`; routes `ip r`; DNS `resolvectl status`; NetworkManager "
        "`nmcli device status`; connectivity `ping -c 3 1.1.1.1` (then `ping -c 3 archlinux.org` "
        "to test DNS); listening sockets `ss -tulpn`.",
        (
            (r"\bnetwork\b|\bnetworking\b", 5),
            (r"\bwifi\b|\bwi-fi\b|\bwireless\b|\bethernet\b", 7),
            (r"\bdns\b|\bresolve\b|\bgateway\b|\bdefault route\b", 6),
            (r"\bip\s+(address|addr|route|link|a|r)\b|\bip\s+-br\b", 8),
            (r"\bnmcli\b|\bnetworkmanager\b|\bresolvectl\b", 7),
            (r"\bno internet\b|\bnot connected\b|\bping\b", 5),
        ),
    ),
    _entry(
        "disk",
        "Disk/space: free space `df -h` (inodes `df -i`); directory sizes "
        "`du -xh --max-depth=1 ~ | sort -h`; devices `lsblk -f`; mount `findmnt /path`. "
        "Clean cache with `sudo paccache -r` and journal with `sudo journalctl --vacuum-size=200M`.",
        (
            (r"\bdisk\b|\bdisks\b|\bstorage\b|\bspace\b", 6),
            (r"\bdf\b|\bdu\b|\blsblk\b|\bfindmnt\b", 7),
            (r"no space left|disk (is )?full|\bfull\b.*\bdisk\b|\bfree\b.*\bspace\b", 9),
            (r"\bpartition\b|\binode\b|\bmount\b", 5),
        ),
    ),
    _entry(
        "processes",
        "Processes: top memory users `ps aux --sort=-%mem | head -15`; top CPU users "
        "`ps aux --sort=-%cpu | head -15`; find a process `pgrep -af NAME`; terminate gracefully "
        "with `kill PID`, only use `kill -9 PID` if it is stuck. OOM kills: "
        "`journalctl -k -b | grep -i 'out of memory'`.",
        (
            (r"\bprocess(es)?\b|\bprogram\b.*\b(using|high|memory|cpu)\b", 6),
            (r"\bhigh\b.*\b(cpu|memory|ram)\b|\b(cpu|memory|ram)\b.*\b(usage|using|hog)\b", 8),
            (r"\boom\b|\bkilled\b|\bkill\b|\bpkill\b|\bpgrep\b", 6),
            (r"\b(ps|top|htop|btop)\b", 2),
            (r"\b(freeze|frozen|slow|lag|unresponsive)\b", 4),
            (r"\bram\b|\bmemory\b", 4),
        ),
    ),
    _entry(
        "memory",
        "Memory: `free -h` shows RAM and swap; `ps aux --sort=-%mem | head -15` finds big "
        "processes; OOM kills are logged by `journalctl -k -b | grep -i 'out of memory'`.",
        (
            (r"\bram\b|\bmemory\b", 5),
            (r"\bswap\b|\boom\b|\bout of memory\b", 7),
            (r"\bfree\s+-h\b", 8),
        ),
    ),
    _entry(
        "shared-libraries",
        "Missing shared library: find the owning package with `sudo pacman -Fy` once, then "
        "`pacman -F libNAME.so`; install it with `sudo pacman -S PKG`. Common owners: "
        "libssl/libcrypto -> openssl; libcurl -> curl; libstdc++ -> gcc-libs; libz -> zlib. "
        "Never guess a package named after the library.",
        (
            (r"error while loading shared libraries", 12),
            (r"cannot open shared object file", 11),
            (r"\bshared librar(y|ies)\b", 7),
            (r"\.so(\.\d+)*\b", 5),
            (r"\bldd\b", 4),
        ),
    ),
    _entry(
        "permissions",
        "Permission denied under /etc, /usr, /var or /boot is a root/directory issue, not a missing "
        "execute bit. Rerun the write with sudo (e.g. `sudo cp SRC /etc/foo.conf`) or `sudoedit FILE`; "
        "never chmod +w/777. User files: check `ls -l PATH`; read-only fs: `findmnt -T PATH`.",
        (
            (r"permission denied", 11),
            (r"\beacces\b|operation not permitted", 9),
            (r"read-only file system", 10),
            (r"access denied", 6),
            (r"\b(permission|permissions|chmod|chown|ownership)\b", 4),
            (r"must be root|are you root|requires root|need root", 8),
            (r"cannot create regular file|cannot open .* for writing|cannot write", 6),
        ),
    ),
    _entry(
        "command-not-found",
        "`command not found`: install a missing program with `sudo pacman -S PKG` (e.g. "
        "`sudo pacman -S htop`); if unsure of the package, run `sudo pacman -Fy` once then "
        "`pacman -F CMD`. If it should exist, check `command -v CMD` and `echo $PATH`.",
        (
            (r"command not found", 12),
            (r"zsh:.*not found", 9),
            (r"bash:.*not found", 9),
            (r"no such file or directory.*(bash|zsh|sh)", 4),
        ),
    ),
    _entry(
        "groups",
        "Groups/admin: `id` lists your groups; add a user to a supplementary group with "
        "`sudo usermod -aG GROUP USER`, then log out and back in (`newgrp GROUP` applies it to the "
        "current shell). On Arch/CachyOS the admin group is `wheel`; configure sudo with `visudo`.",
        (
            (r"\busermod\b|\bnewgrp\b", 8),
            (r"\badd\b.*\bgroup\b|\bgroup\b.*\badd\b", 7),
            (r"\b(wheel|sudoers|sudo group|groups?)\b", 5),
            (r"\bpermission\b.*\buser\b|\buser\b.*\bpermission\b", 3),
        ),
    ),
    _entry(
        "kernel-boot",
        "Boot/initramfs: rebuild initramfs on Arch with `sudo mkinitcpio -P`; GRUB config is "
        "regenerated with `sudo grub-mkconfig -o /boot/grub/grub.cfg` (only if using GRUB). "
        "CachyOS kernels can be managed with the Kernel Manager or pacman; do not remove the "
        "running kernel.",
        (
            (r"\binitramfs\b|\bmkinitcpio\b", 9),
            (r"\bgrub\b|\bbootloader\b", 8),
            (r"\bboot\b.*\b(fail|broken|issue|problem)\b|\bkernel\b.*\b(update|install|remove|manage)\b", 5),
        ),
    ),
    # ------------------------------------------------------- Explain: commands
    _entry(
        "explain-pacman",
        "pacman operations: -S install; -Syu refreshes databases AND full-upgrades; -Sy alone only "
        "refreshes databases (it does NOT upgrade packages) and is unsafe/partial; -Q query "
        "installed, -Qi info, -Qo owner of path, -Ql files, -Qs search installed; -R remove, -Rns "
        "remove with unneeded deps and config backups; -Ss search repos, -Si repo info, -Sc clean "
        "cache, -F file query (run `-Fy` as root first), -U install local package file.",
        commands=("pacman",),
        families=_ARCH,
    ),
    _entry(
        "explain-tar",
        "tar flags: -c create, -x extract, -t list, -f ARCHIVE read/write that archive file, -z "
        "gzip, -j bzip2, -J xz, -v verbose, -C DIR change directory before extracting/adding. "
        "Bundled flags like -xzf mean -x -z -f. `tar -xzf FILE -C DIR` extracts a gzip tarball "
        "into DIR; the archive FILE is not deleted or moved.",
        commands=("tar",),
    ),
    _entry(
        "explain-ss",
        "ss flags: -t TCP, -u UDP, -l listening sockets, -p show process (root needed for other "
        "users' processes), -n numeric addresses/ports (no DNS/service names), -a all sockets, "
        "-4/-6 IPv4/IPv6, -w raw sockets. `ss -tulpn` lists listening TCP and UDP sockets with "
        "numeric ports and process names; there is no raw-socket flag in -tulpn.",
        commands=("ss", "netstat"),
    ),
    _entry(
        "explain-systemctl",
        "systemctl: status UNIT shows state/recent logs; start/stop/restart UNIT act now; enable "
        "UNIT starts at boot, disable removes it; enable --now starts immediately too; "
        "--failed lists failed units; daemon-reload reloads unit files after edits; list-units "
        "lists loaded units; is-active/is-enabled check state. Needs sudo for changes.",
        commands=("systemctl",),
    ),
    _entry(
        "explain-journalctl",
        "journalctl: -u UNIT filter by systemd unit, -b current boot (or -b -1 previous), -e jump "
        "to end, -f follow live, -n N last N lines, -p err priority errors, -k kernel messages, "
        "-r reverse order, --since/--until filter time, --vacuum-size=200M trim old logs, "
        "disk usage with --disk-usage. Reading system logs may need root or the systemd-journal "
        "group; --no-pager prints directly (useful in pipes).",
        commands=("journalctl",),
    ),
    _entry(
        "explain-chmod",
        "chmod changes permissions: numeric mode e.g. 755 = owner rwx, group r-x, others r-x; 644 "
        "= rw-r--r--. Symbolic: u/g/o (user/group/other), a (all), + add, - remove, = set, r/w/x "
        "read/write/execute. -R is recursive (dangerous on system directories). Avoid 777 on "
        "anything sensitive. Directories need x to be entered.",
        commands=("chmod",),
    ),
    _entry(
        "explain-chown",
        "chown changes file owner and optionally group: `chown USER FILE`, `chown USER:GROUP FILE`, "
        "`chown :GROUP FILE` (or `chgrp GROUP FILE`); -R applies recursively and can break system "
        "ownership; -v verbose, --from=OLD only change matching current owner. Usually needs sudo.",
        commands=("chown", "chgrp"),
    ),
    _entry(
        "explain-find",
        "find PATH EXPRESSION: -name PATTERN filename glob, -iname case-insensitive, -type f/d/l "
        "file/dir/symlink, -maxdepth N, -size +100M, -mtime -7 modified within 7 days, -user/-perm "
        "owner/permissions, -not negates, -o OR, -print0 with xargs -0. -delete removes matches, "
        "-exec CMD {} \\; runs CMD per match (-exec ... {} + batches). Use -delete/-exec with care.",
        commands=("find",),
    ),
    _entry(
        "explain-grep",
        "grep PATTERN FILE: -r recursive, -R follows symlinks, -i ignore case, -n line numbers, "
        "-v invert match, -w whole word, -l only matching filenames, -L non-matching filenames, "
        "-E extended regex, -F fixed string, -c count, -C N context lines, -q quiet, --exclude-dir "
        "skip directories; -P PCRE (GNU grep). `grep -rn PATTERN DIR` searches recursively.",
        commands=("grep", "egrep", "rg", "ripgrep"),
    ),
    _entry(
        "explain-rsync",
        "rsync: -a archive mode (-rlptgoD, preserves perms/times/symlinks), -v verbose, -h human "
        "numbers, -z compress, -P show progress and allow resume, --delete remove extras in "
        "destination, -n/--dry-run simulate, -L follow symlinks, -e ssh use SSH, -u skip newer "
        "files. A trailing slash on SOURCE (`src/`) copies its contents; without it the directory "
        "itself is copied.",
        commands=("rsync",),
    ),
    _entry(
        "explain-curl",
        "curl URL fetches a URL: -L follow redirects, -f fail on HTTP errors, -s silent, -S show "
        "errors in silent mode, -o FILE save to file, -O save with remote filename, -I headers "
        "only (HEAD), -X METHOD, -H 'K: V' header, -d data (POST), -u user:pass basic auth, -k "
        "skip TLS verification (insecure), -v verbose. `curl -fsSL URL -o FILE` is a safe download.",
        commands=("curl",),
    ),
    _entry(
        "explain-wget",
        "wget URL downloads files: -O FILE output filename, -q quiet, -c continue, -r recursive, "
        "-P DIR save directory, --spider check existence, -nv brief output. Avoid piping downloads "
        "directly into a shell.",
        commands=("wget",),
    ),
    _entry(
        "explain-df-du",
        "df shows filesystem usage: -h human sizes, -i inodes, -T filesystem type, -x TYPE exclude. "
        "du shows directory usage: -h human, -s summary only, -x stay on one filesystem, "
        "--max-depth=N depth limit; default unit is KiB. `du -xh --max-depth=1 ~ | sort -h` finds "
        "large directories in your home.",
        commands=("df", "du"),
    ),
    _entry(
        "explain-lsblk",
        "lsblk lists block devices: -f shows filesystem type, label, UUID and mountpoint; -o "
        "COLUMNS picks columns; -p prints full device paths (/dev/sda1); -S SCSI devices; -J JSON. "
        "Read-only; does not mount or format anything.",
        commands=("lsblk", "findmnt", "blkid"),
    ),
    _entry(
        "explain-ip",
        "ip: `ip a` / `ip addr show` addresses, `ip -br a` brief; `ip r` routes (default via ...), "
        "`ip l` links; `ip link set DEV up|down` changes interface state; `ip addr add ADDR/CIDR "
        "dev DEV` / `ip addr del` modify addresses; `ip neigh` ARP table; `ip -s link` stats. "
        "Changes need root and are not persistent across reboots without NetworkManager/systemd-networkd.",
        commands=("ip",),
    ),
    _entry(
        "explain-paccache",
        "paccache manages the pacman package cache: -r removes old cached versions keeping the 3 "
        "most recent per package (use -rk1 to keep 1), -a considers all cached versions including "
        "installed ones, -u only uninstalled packages, -d delete instead of moving to a trash dir, "
        "-v verbose, -q quiet. Needs root for /var/cache/pacman/pkg.",
        commands=("paccache",),
        families=_ARCH,
    ),
    _entry(
        "explain-pkgfile",
        "pkgfile searches which Arch package owns a file: -u/--update refresh the file database "
        "(root; `pkgfile -u` or `pkgfile -U` for a user cache), -b/--binaries search only bin dirs, "
        "-s/--search accepted, -l/--list list files in a package, -v verbose. `pkgfile -b htop` "
        "finds the package providing the htop command (database must be updated first).",
        commands=("pkgfile",),
        families=_ARCH,
    ),
    _entry(
        "explain-chwd",
        "chwd is CachyOS hardware detection: --list shows available profiles for detected devices, "
        "--detail gives details, --check PROFILE checks a profile, --install/-i PROFILE installs "
        "a profile, --autoconfigure/-a auto-installs matching hardware/kernel profiles, --remove/-r "
        "PROFILE uninstalls, --force/-f reinstalls. Installing/removing needs root.",
        commands=("chwd",),
        families=_ARCH,
    ),
    _entry(
        "explain-ssh",
        "ssh options: `user@host` login, -p PORT, -i KEY identity file, -v verbose (repeat for more "
        "debug), -L local:host:remote local port forward, -R remote:host:local remote forward, "
        "-D SOCKS proxy, -N no remote command, -T no pseudo-terminal, -J jump host, -o OPTION=value "
        "set ssh_config option, -t force tty. Host settings live in ~/.ssh/config.",
        commands=("ssh", "scp", "sftp"),
    ),
    _entry(
        "explain-ps-kill",
        "ps shows processes: aux all processes with users, -ef full listing, --sort=-%mem or "
        "-%cpu sort, -p PID select, -C NAME by command name. kill sends signals: default TERM (15, "
        "graceful), -9 KILL (forced, cannot be caught), -HUP reload some daemons, -l list signals. "
        "pkill/killall match by name.",
        commands=("ps", "kill", "pkill", "killall", "pgrep"),
    ),
    _entry(
        "explain-sed",
        "sed edits a stream: `s/OLD/NEW/` substitute first per line, `s/OLD/NEW/g` all on line, "
        "`s/OLD/NEW/I` case-insensitive (GNU), -i edit files in place (GNU; optional suffix makes "
        "a backup), -n suppress auto-print (combine with `p`), -E extended regex, `/PATTERN/d` "
        "delete matching lines, `-e` multiple expressions. Quote expressions in single quotes.",
        commands=("sed",),
    ),
    _entry(
        "explain-awk",
        "awk 'PATTERN {ACTION}' FILE processes whitespace-separated fields: $0 whole line, $1..$NF "
        "fields, NR record number, NF field count, -F sets field separator, -v var=value passes a "
        "variable, BEGIN/END run before/after input. `awk -F: '{print $1}' /etc/passwd` prints "
        "usernames. Single-quote the program.",
        commands=("awk", "gawk"),
    ),
    _entry(
        "explain-files-basic",
        "Basic file ops: cp copies (-r recursive, -a preserve attributes, -i prompt, -u only newer), "
        "mv moves/renames, rm removes (-r recursive, -f force, -i prompt before removing), ln -s "
        "creates a symlink, mkdir -p creates parents, touch updates timestamps/creates empty file, "
        "ls -l long listing, -a include hidden, -h human sizes, -t sort by time. rm has no trash; "
        "double-check paths.",
        commands=("cp", "mv", "rm", "ln", "mkdir", "touch", "ls"),
    ),
)


_SUDO_VALUE_OPTIONS = {
    "-u", "--user", "-g", "--group", "-h", "--host", "-p", "--prompt",
    "-C", "--close-from", "-T", "--command-timeout", "-r", "--role",
    "-t", "--type", "-U", "--other-user", "-R", "--chroot",
}
_WRAPPER_VALUE_OPTIONS = {
    "nice": {"-n", "--adjustment"},
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "ionice": {"-c", "--class", "-n", "--classdata"},
    "watch": {"-n", "--interval", "-d", "--differences"},
}

_MODIFIER_NAMES = {"sudo", "doas", "env", "command", "time", "nice", "ionice", "nohup", "timeout", "exec", "watch"}


def _normalize_command_name(command: str) -> str:
    text = command.strip()
    if not text:
        return ""
    try:
        tokens = text.split()
    except ValueError:  # pragma: no cover - split() itself does not raise
        return ""
    if not tokens:
        return ""
    idx = 0
    # Leading environment assignments, e.g. `LANG=C LC_ALL=C ss -tulpn`.
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
        idx += 1
    while idx < len(tokens):
        token = tokens[idx]
        base = token.rsplit("/", 1)[-1].lower()
        if base not in _MODIFIER_NAMES:
            return base
        idx += 1
        takes_value = _WRAPPER_VALUE_OPTIONS.get(base, set())
        if base in {"sudo", "doas"}:
            takes_value = _SUDO_VALUE_OPTIONS
        # Skip wrapper options (and a following value when the option takes one).
        while idx < len(tokens) and tokens[idx].startswith("-") and tokens[idx] != "-":
            option = tokens[idx]
            idx += 1
            if base == "env" and "=" in option:
                continue
            if option == "--":
                break
            if option in takes_value:
                idx += 1
        if base == "timeout" and idx < len(tokens):
            idx += 1  # skip the mandatory duration argument
        # Skip inline env assignments after env/sudo, e.g. `env LANG=C ss`.
        while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
            idx += 1
    return "" if idx >= len(tokens) else tokens[idx].rsplit("/", 1)[-1].lower()


def _render(entry: _Entry, distro: DistroInfo) -> str:
    aur = ", ".join(distro.aur_helpers) if distro.aur_helpers else "none"
    return (
        entry.text.replace("{aur}", aur)
        .replace("{distro}", distro.pretty_name)
        .replace("{pkgmgr}", distro.package_manager)
    )


def _allowed(entry: _Entry, distro: DistroInfo) -> bool:
    if entry.families and distro.family not in entry.families:
        return False
    if entry.requires_tool and not distro.has_tool(entry.requires_tool):
        return False
    return True


def select_references(
    mode: str,
    text: str,
    distro: DistroInfo,
    *,
    limit: int = 2,
    max_chars: int = MAX_REFERENCE_CHARS,
) -> list[Reference]:
    """Return the most relevant verified reference snippets for the task."""
    if not text.strip():
        return []

    if mode == "explain":
        command_name = _normalize_command_name(text)
        chosen = [
            entry
            for entry in _ENTRIES
            if command_name in entry.commands and _allowed(entry, distro)
        ]
        refs: list[Reference] = []
        used = 0
        for entry in chosen:
            rendered = _render(entry, distro)
            if refs and used + len(rendered) > max_chars:
                continue
            refs.append(Reference(entry.id, rendered, 100))
            used += len(rendered)
            if len(refs) >= limit:
                break
        if refs:
            return refs

    haystack = text.lower()
    scored: list[tuple[int, int, _Entry]] = []
    for index, entry in enumerate(_ENTRIES):
        if entry.commands and not entry.rules:
            continue  # glossary entries are for explain mode only
        if not _allowed(entry, distro):
            continue
        score = sum(weight for pattern, weight in entry.rules if pattern.search(haystack))
        if score > 0:
            scored.append((score, index, entry))
    if not scored:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    top_score = scored[0][0]
    threshold = max(3, int(top_score * 0.55))
    refs = []
    used = 0
    for score, _index, entry in scored:
        if score < threshold:
            break
        rendered = _render(entry, distro)
        if refs and used + len(rendered) > max_chars:
            break
        refs.append(Reference(entry.id, rendered, score))
        used += len(rendered)
        if len(refs) >= limit:
            break
    return refs


def reference_block(refs: list[Reference]) -> str:
    if not refs:
        return ""
    lines = ["Verified reference (follow it over your own assumptions):"]
    for ref in refs:
        lines.append(f"- {ref.text}")
    return "\n".join(lines)
