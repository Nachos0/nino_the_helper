"""Deterministic risk classification, hard blocks, and shell execution.

Model output is untrusted. The model's own risk label is advisory; the checks
here are authoritative and are also used for commands passed to `nino run`.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from enum import IntEnum


class Risk(IntEnum):
    READ_ONLY = 0
    MODIFIES = 1
    DESTRUCTIVE = 2

    @property
    def label(self) -> str:
        return {
            Risk.READ_ONLY: "read-only",
            Risk.MODIFIES: "modifies-system",
            Risk.DESTRUCTIVE: "destructive",
        }[self]

    @classmethod
    def parse(cls, value: object) -> "Risk":
        text = str(value or "").strip().lower()
        if text in {"read-only", "readonly", "read only", "safe"}:
            return cls.READ_ONLY
        if text in {"destructive", "dangerous", "critical"}:
            return cls.DESTRUCTIVE
        return cls.MODIFIES


_SEPARATORS = {";", "&&", "||", "|", "&"}
_REDIR_OPS = {">", ">>", ">|", "<", "<<", "<<<", "<>", ">&", "&>", "&>>", "<<-"}
_WRAPPERS = {
    "sudo", "doas", "env", "nice", "ionice", "timeout", "time", "command",
    "exec", "nohup", "xargs", "watch",
}
_PLACEHOLDER_RE = re.compile(r"<[A-Za-z][A-Za-z0-9_.-]*>|\bYOUR_[A-Z0-9_]+\b")

_CRITICAL_ROOTS = (
    "bin", "boot", "dev", "etc", "home", "lib", "lib64", "proc", "root",
    "run", "sbin", "sys", "usr", "var",
)
_CRITICAL_EXACT = {"/"} | {f"/{name}" for name in _CRITICAL_ROOTS}
_CRITICAL_GLOB_RE = re.compile(
    r"^/(?:" + "|".join(_CRITICAL_ROOTS) + r")?/?\*+$"
)
_HOME = os.path.expanduser("~").rstrip("/")
_BLOCK_DEVICE_RE = re.compile(
    r"^/dev/(?:sd[a-z]|nvme\d|hd[a-z]|vd[a-z]|mmcblk\d|md\d|dm-\d|disk)"
)
_CRITICAL_SYSTEM_PATH_RE = re.compile(r"^/(?:etc|usr|boot|lib|lib64|bin|sbin|var/lib)(?:/|$)")


# ------------------------------------------------------------------ helpers

def _norm_target(target: str) -> str:
    value = target.strip().strip("\"'")
    if not value:
        return value
    if value in {"~", "~/"}:
        value = _HOME
    elif value.startswith("~/"):
        value = _HOME + value[1:]
    elif value in {"$HOME", "${HOME}"}:
        value = _HOME
    elif value.startswith("$HOME/"):
        value = _HOME + value[5:]
    elif value.startswith("${HOME}/"):
        value = _HOME + value[7:]
    return value


def _is_critical_target(target: str) -> bool:
    value = _norm_target(target)
    if not value:
        return False
    value = value.rstrip("/") or "/"
    if value in _CRITICAL_EXACT:
        return True
    if _HOME and value in {_HOME, _HOME + "/*", _HOME + "/.*"}:
        return True
    return bool(_CRITICAL_GLOB_RE.match(value))


def _has_flag(args: list[str], short: str, long: str | None = None) -> bool:
    for arg in args:
        if arg == "--":
            break
        if long and (arg == long or arg.startswith(long + "=")):
            return True
        if len(arg) > 1 and arg[0] == "-" and not arg.startswith("--") and short in arg[1:]:
            return True
    return False


def _is_recursive(args: list[str]) -> bool:
    for arg in args:
        if arg == "--":
            break
        if arg == "--recursive":
            return True
        if len(arg) > 1 and arg[0] == "-" and not arg.startswith("--") and ("r" in arg[1:] or "R" in arg[1:]):
            return True
    return False


def _non_option_args(args: list[str]) -> list[str]:
    out: list[str] = []
    after_dash = False
    for arg in args:
        if not after_dash and arg == "--":
            after_dash = True
            continue
        if not after_dash and arg.startswith("-") and arg != "-":
            continue
        out.append(arg)
    return out


def _split_segments(command: str) -> list[list[str]] | None:
    """Tokenize a shell command into simple-command segments, dropping redirects."""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None

    segments: list[list[str]] = []
    current: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        is_redir = tok in _REDIR_OPS or (tok and set(tok) <= set("<>"))
        if is_redir:
            if current and current[-1].isdigit():
                current.pop()
            if i + 1 < len(tokens) and tokens[i + 1] not in _SEPARATORS and tokens[i + 1] != "\n":
                i += 2
            else:
                i += 1
            continue
        if tok == "\n" or tok in _SEPARATORS or (tok and set(tok) <= set(";|&")):
            if current:
                segments.append(current)
                current = []
            i += 1
            continue
        current.append(tok)
        i += 1
    if current:
        segments.append(current)
    return segments


def _strip_wrappers(tokens: list[str]) -> tuple[list[str], bool]:
    """Strip wrappers such as sudo/env/nice/xargs. Returns (tokens, elevated)."""
    elevated = False
    tokens = list(tokens)
    while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
        tokens.pop(0)
    while tokens:
        head = tokens[0].rsplit("/", 1)[-1]
        if head not in _WRAPPERS:
            break
        if head in {"sudo", "doas"}:
            elevated = True
            tokens.pop(0)
            if head == "sudo":
                with_arg = {
                    "-u", "-g", "-h", "-p", "-C", "-T", "-r", "-t", "-U", "-D",
                    "--user", "--group", "--host", "--prompt", "--close-from",
                    "--command-timeout", "--chdir", "--role", "--type", "--other-user",
                }
            else:
                with_arg = {"-u", "-C"}
            while tokens and tokens[0].startswith("-"):
                opt = tokens.pop(0)
                if opt == "--":
                    break
                if opt in with_arg and tokens:
                    tokens.pop(0)
            continue
        if head == "env":
            tokens.pop(0)
            while tokens and (tokens[0].startswith("-") or "=" in tokens[0]):
                opt = tokens.pop(0)
                if opt in {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"} and tokens:
                    tokens.pop(0)
                if opt == "--":
                    break
            continue
        if head in {"nice", "ionice", "timeout", "watch"}:
            tokens.pop(0)
            while tokens and tokens[0].startswith("-"):
                opt = tokens.pop(0)
                if opt in {"-n", "-c", "--adjustment", "-s", "--signal"} and tokens:
                    tokens.pop(0)
                if opt == "--":
                    break
            if head == "timeout" and tokens:
                tokens.pop(0)  # duration
            continue
        if head == "command":
            if any(t in {"-v", "-V"} for t in tokens[1:]):
                break  # keep `command -v X` as its own read-only command
            tokens.pop(0)
            while tokens and tokens[0].startswith("-"):
                opt = tokens.pop(0)
                if opt == "--":
                    break
            continue
        if head == "exec":
            tokens.pop(0)
            while tokens and tokens[0].startswith("-"):
                opt = tokens.pop(0)
                if opt == "-a" and tokens:
                    tokens.pop(0)
                if opt == "--":
                    break
            continue
        if head == "xargs":
            tokens.pop(0)
            with_arg = {"-I", "-i", "-L", "-l", "-n", "-P", "-s", "-d", "-E", "-e", "-a"}
            while tokens and tokens[0].startswith("-"):
                opt = tokens.pop(0)
                if opt in with_arg and tokens:
                    tokens.pop(0)
            continue
        tokens.pop(0)  # nohup, time
    return tokens, elevated


def _iter_simple_commands(command: str):
    segments = _split_segments(command)
    if segments is None:
        return
    for segment in segments:
        inner, elevated = _strip_wrappers(segment)
        if not inner:
            continue
        base = inner[0].rsplit("/", 1)[-1].lower()
        yield base, inner[1:], elevated


# --------------------------------------------------------------- hard blocks

_RAW_BLOCK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r":\s*\(\s*\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.IGNORECASE),
        "fork bomb",
    ),
    (
        re.compile(r"\b(curl|wget)\b[^\n]*\|\s*(?:sudo\s+)?(?:ba|z|da|k|fi)?sh\b", re.IGNORECASE),
        "piping a download directly into a shell",
    ),
    (
        re.compile(r"\b(curl|wget)\b[^\n]*\|\s*(?:sudo\s+)?(?:python[0-9.]*|perl|ruby|node)\b", re.IGNORECASE),
        "piping a download directly into an interpreter",
    ),
    (
        re.compile(r"\b(?:ba|z|da|k)?sh\s+<\(\s*(?:curl|wget)\b", re.IGNORECASE),
        "executing a downloaded script via process substitution",
    ),
    (
        re.compile(r"--no-preserve-root\b", re.IGNORECASE),
        "recursive delete with --no-preserve-root",
    ),
    (
        re.compile(
            r"\bdd\b[^;&|]*\bof=/dev/(?:sd[a-z]|nvme\d|hd[a-z]|vd[a-z]|mmcblk\d|md\d|dm-\d|disk)",
            re.IGNORECASE,
        ),
        "raw write to a block device",
    ),
    (
        re.compile(
            r"(?:^|[\s;&|])>>?\s*/dev/(?:sd[a-z]|nvme\d|hd[a-z]|vd[a-z]|mmcblk\d|md\d|dm-\d|disk)",
            re.IGNORECASE,
        ),
        "redirecting output to a block device",
    ),
)


def _partition_tool_is_listing(base: str, args: list[str]) -> bool:
    if base in {"fdisk", "sfdisk", "gdisk"}:
        return "-l" in args or "--list" in args
    if base == "sgdisk":
        return any(a in {"-p", "--print", "-i", "--info", "-v", "--version"} or a.startswith("--print") for a in args)
    if base == "parted":
        if "-l" in args or "--list" in args:
            return True
        return "print" in args and not any(
            a in {"mklabel", "mkpart", "rm", "resizepart", "mkfs", "set"} for a in args
        )
    return False


def _find_root_delete(args: list[str]) -> bool:
    if "-delete" not in args:
        return False
    return any(_is_critical_target(p) for p in _non_option_args(args))


def _find_root_exec_rm(args: list[str]) -> bool:
    markers = {"-exec", "-execdir", "-ok", "-okdir"}
    indexes = [i for i, a in enumerate(args) if a in markers]
    if not indexes:
        return False
    start = indexes[0]
    rest = args[start + 1 :]
    if not rest:
        return False
    base = rest[0].rsplit("/", 1)[-1]
    if base in {"rm"} and not _is_recursive(rest[1:]):
        return False
    if base not in {"rm", "shred"}:
        return False
    return any(_is_critical_target(p) for p in _non_option_args(args[:start]))


def block_reason(command: str, *, for_execution: bool = True) -> str | None:
    """Return a hard-block reason, or None if the command may be offered.

    Hard blocks cover catastrophic operations (and, for execution, commands
    containing placeholders or multiple lines). They are refused even after
    confirmation; the user can still run them manually outside Nino.
    """
    text = command.strip()
    if not text:
        return "empty command"
    if "\n" in text or "\r" in text:
        return "multi-line commands are not supported"
    if "\x00" in text:
        return "command contains a null byte"
    if for_execution and _PLACEHOLDER_RE.search(text):
        return "command contains a placeholder (<...>); replace it with a real value first"

    for pattern, reason in _RAW_BLOCK_PATTERNS:
        if pattern.search(text):
            return reason

    segments = _split_segments(text)
    if segments is None:
        return "command has invalid shell quoting" if for_execution else None

    for segment in segments:
        inner, _elevated = _strip_wrappers(segment)
        if not inner:
            continue
        base = inner[0].rsplit("/", 1)[-1].lower()
        args = inner[1:]

        if base == "rm":
            if _is_recursive(args) and any(_is_critical_target(t) for t in _non_option_args(args)):
                return "recursive delete of a critical path"
        elif base == "find":
            if _find_root_delete(args) or _find_root_exec_rm(args):
                return "recursive delete via find on a critical path"
        elif base in {"chmod", "chown", "chgrp", "setfacl", "chattr"}:
            if _is_recursive(args) and any(_is_critical_target(t) for t in _non_option_args(args)):
                return "recursive permission/ownership change on a critical path"
        elif base == "mkfs" or base.startswith("mkfs.") or base in {
            "mke2fs", "mkdosfs", "mkntfs", "mkswap", "mkexfatfs",
        }:
            if not any(a in {"-h", "--help", "-V", "--version"} for a in args):
                return "disk formatting command"
        elif base in {"wipefs", "blkdiscard"}:
            harmless = _has_flag(args, "n", "--no-act") or any(
                a in {"-h", "--help", "-V", "--version"} for a in args
            )
            if not harmless:
                return "disk signature/filesystem erasure"
        elif base in {"fdisk", "sfdisk", "cfdisk", "gdisk", "sgdisk", "parted"}:
            if not _partition_tool_is_listing(base, args):
                return "disk partitioning command"
        elif base == "shred":
            if any(a.startswith("/dev/") for a in args):
                return "shredding a device"
        elif base == "mv":
            if any((_norm_target(t).rstrip("/") or "/") in _CRITICAL_EXACT for t in _non_option_args(args)):
                return "moving a critical system path"
        elif base in {"kill", "pkill", "killall"}:
            kill_signal = any(a in {"-9", "-KILL", "-SIGKILL", "--signal=KILL", "--signal=9"} for a in args) or (
                "-s" in args and "KILL" in " ".join(args).upper()
            )
            if kill_signal and any(a == "-1" for a in args):
                return "killing every process"
    return None


# ------------------------------------------------------------------ risk

_MODIFYING_SUBCOMMANDS = {
    "systemctl": {
        "start", "stop", "restart", "reload", "reload-or-restart", "try-restart",
        "enable", "disable", "reenable", "mask", "unmask", "preset", "preset-all",
        "daemon-reload", "daemon-reexec", "isolate", "link", "revert", "edit",
        "set-default", "set-property", "freeze", "thaw", "kill", "clean", "reset-failed",
    },
    "service": {"start", "stop", "restart", "reload", "force-reload"},
    "apt": {
        "update", "upgrade", "full-upgrade", "install", "remove", "purge",
        "autoremove", "dist-upgrade", "build-dep", "source", "download", "clean",
        "autoclean", "reinstall",
    },
    "dnf": {
        "install", "remove", "erase", "update", "upgrade", "autoremove",
        "distro-sync", "downgrade", "reinstall", "clean", "group", "module",
        "config-manager", "swap",
    },
    "zypper": {
        "install", "in", "remove", "rm", "update", "up", "dup", "refresh", "ref",
        "ar", "addrepo", "patch", "dist-upgrade",
    },
    "apk": {"add", "del", "update", "upgrade", "fix", "cache", "lock", "unlock"},
    "flatpak": {
        "install", "uninstall", "update", "repair", "make-current", "override",
        "remote-add", "remote-delete",
    },
    "snap": {
        "install", "remove", "refresh", "revert", "enable", "disable", "connect", "disconnect",
    },
}

_PACMAN_LONG_FLAGS = {
    "sync": "S", "remove": "R", "upgrade": "U", "query": "Q", "files": "F", "deptest": "T",
    "search": "s", "info": "i", "list": "l", "groups": "g", "print": "p", "quiet": "q",
    "refresh": "y", "sysupgrade": "u", "clean": "c", "downloadonly": "w",
}

_PASSIVE_BINARIES = {
    "ls", "cat", "tac", "nl", "head", "tail", "less", "more", "wc", "stat", "file",
    "readlink", "realpath", "basename", "dirname", "pwd", "echo", "printf", "true", "false",
    "test", "[", "[[", "sort", "uniq", "cut", "tr", "paste", "join", "comm", "diff", "cmp",
    "md5sum", "sha1sum", "sha256sum", "sha512sum", "cksum", "b2sum", "xxd", "hexdump",
    "od", "strings", "rev", "fold", "column", "expand", "unexpand", "pr", "numfmt",
    "which", "whereis", "type", "man", "apropos", "whatis", "info", "whoami", "id",
    "groups", "users", "who", "w", "last", "lastlog", "logname", "tty", "uname",
    "lsb_release", "nproc", "lscpu", "lsmem", "lsblk", "lspci", "lsusb", "dmidecode",
    "uptime", "free", "vmstat", "iostat", "mpstat", "sar", "pidstat", "sensors", "df",
    "du", "findmnt", "mountpoint", "blkid", "systemd-analyze", "systemd-detect-virt",
    "ps", "pgrep", "pidof", "top", "htop", "btop", "iotop", "iftop", "nload", "ss",
    "netstat", "lsof", "ping", "ping6", "traceroute", "tracepath", "mtr", "dig",
    "nslookup", "host", "getent", "ethtool", "arp", "printenv", "env", "locale", "cal",
    "grep", "egrep", "fgrep", "rg", "ag", "ack", "fzf", "jq", "yq", "tree", "pactree",
    "checkupdates", "pacman-conf", "ldd", "nm", "objdump", "readelf", "namei", "lsattr",
    "getfacl", "getenforce", "aa-status", "pkgfile", "modinfo", "lvs", "vgs", "pvs",
    "zcat", "bzcat", "xzcat", "zless",
}

_GIT_READ_ONLY = {
    None, "status", "log", "diff", "show", "blame", "rev-parse", "describe",
    "shortlog", "grep", "ls-files", "ls-tree", "cat-file", "whatchanged",
}


def _first_subcommand(args: list[str]) -> str | None:
    for arg in args:
        if arg == "--":
            continue
        if not arg.startswith("-"):
            return arg.lower()
    return None


def _readonly_by_rule(base: str, args: list[str]) -> bool | None:
    """Return True (read-only), False (modifies), or None (use default rules)."""
    if base in {"pacman", "paru", "yay"}:
        upper: set[str] = set()
        lower: set[str] = set()
        for arg in args:
            if arg == "--":
                break
            if arg.startswith("--"):
                name = arg[2:]
                if name in {"help", "version"}:
                    return True
                mapped = _PACMAN_LONG_FLAGS.get(name)
                if mapped:
                    (upper if mapped.isupper() else lower).add(mapped)
            elif len(arg) > 1 and arg[0] == "-":
                for ch in arg[1:]:
                    (upper if ch in "SRUDQFTV" else lower).add(ch)
        if "S" in upper:
            if lower & set("yucw"):
                return False
            return bool(lower & set("silpg"))
        if upper & {"R", "U", "D"}:
            return False
        if "F" in upper:
            return "y" not in lower
        if upper & {"Q", "T", "V"}:
            return True
        if not upper:
            return "h" in lower or None
        return None

    if base == "paccache":
        if any(a in {"-h", "--help", "-V", "--version"} for a in args):
            return True
        return not _has_flag(args, "r", "--remove")
    if base == "pkgfile":
        if any(a in {"-h", "--help", "-V", "--version"} for a in args):
            return True
        return not (_has_flag(args, "u", "--update") or _has_flag(args, "U"))
    if base == "chwd":
        if any(a in {"--list", "--list-all", "--list-installed", "--detail", "-d", "--check", "-c", "--help", "-h", "--version", "-V"} for a in args):
            return True
        if any(a in {"-a", "--autoconfigure", "-i", "--install", "-r", "--remove", "-f", "--force"} for a in args):
            return False
        return True
    if base == "reflector":
        return not any(a == "--save" or a.startswith("--save=") or a in {"-o", "--output"} for a in args)
    if base == "cachyos-rate-mirrors":
        return False
    if base == "cachyos-keyring":
        return False
    if base == "systemctl":
        if any(a in {"--failed", "--version", "--help", "-h"} for a in args):
            return True
        sub = _first_subcommand(args)
        if sub is None:
            return True
        if sub in {"poweroff", "reboot", "halt", "kexec", "soft-reboot", "rescue", "emergency", "suspend", "hibernate", "hybrid-sleep"}:
            return False
        return sub not in _MODIFYING_SUBCOMMANDS["systemctl"]
    if base == "service":
        pos = _non_option_args(args)
        if len(pos) < 2:
            return True
        action = pos[1].lower()
        if action == "status":
            return True
        if action in _MODIFYING_SUBCOMMANDS["service"]:
            return False
        return None
    if base == "journalctl":
        if any(a.startswith("--vacuum-") or a in {"--rotate", "--flush", "--sync", "--setup-keys", "--update-catalog"} for a in args):
            return False
        return True
    if base in {"apt", "apt-get", "apt-cache"}:
        if base == "apt-cache":
            return True
        sub = _first_subcommand(args)
        return True if sub is None else sub not in _MODIFYING_SUBCOMMANDS["apt"]
    if base in {"dnf", "yum"}:
        sub = _first_subcommand(args)
        if sub == "clean":
            return False
        return True if sub is None else sub not in _MODIFYING_SUBCOMMANDS["dnf"]
    if base in {"zypper", "apk"}:
        sub = _first_subcommand(args)
        return True if sub is None else sub not in _MODIFYING_SUBCOMMANDS[base]
    if base in {"xbps-install", "xbps-remove"}:
        return False
    if base == "xbps-query":
        return True
    if base == "emerge":
        return any(a in {"-s", "--search", "-S", "--searchdesc", "-p", "--pretend"} for a in args)
    if base in {"flatpak", "snap"}:
        sub = _first_subcommand(args)
        return True if sub is None else sub not in _MODIFYING_SUBCOMMANDS[base]
    if base == "command":
        return any(a in {"-v", "-V"} for a in args)
    if base == "rm":
        return any(a in {"--help", "--version"} for a in args)
    if base in {"rmdir", "cp", "mv", "ln", "mkdir", "touch", "truncate", "tee", "install", "patch", "mknod", "zip"}:
        return False
    if base in {"chmod", "chown", "chgrp", "setfacl", "chattr"}:
        return any(a in {"--help", "--version"} for a in args)
    if base == "find":
        if any(a in {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"} for a in args):
            return False
        return True
    if base == "sed":
        for a in args:
            if a == "-i" or a.startswith("-i") or a.startswith("--in-place"):
                return False
            if len(a) > 1 and a[0] == "-" and not a.startswith("--") and "i" in a[1:] and "e" not in a[1:]:
                return False
        return True
    if base in {"awk", "gawk", "mawk"}:
        return not any(re.search(r"\bsystem\s*\(|\bprint[f]?\b[^;}]*[>|]", a) for a in args)
    if base == "tar":
        if "--delete" in args:
            return False
        long_write = {"--extract", "--get", "--create", "--append", "--update", "--concatenate", "--catenate"}
        if any(a in long_write for a in args):
            return False
        if any(a in {"--list", "--diff", "--compare"} for a in args):
            return True
        for a in args:
            if a.startswith("-") and not a.startswith("--"):
                letters = a[1:]
                if any(ch in letters for ch in "cxruA"):
                    return False
                if any(ch in letters for ch in "td"):
                    return True
            elif not a.startswith("-"):
                break
        return None
    if base == "unzip":
        for a in args:
            if a.startswith("-") and not a.startswith("--"):
                return any(ch in a[1:] for ch in "ltvZp")
            if not a.startswith("-"):
                break
        return False
    if base in {"gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "zstd", "unzstd"}:
        return _has_flag(args, "c", "--stdout") or _has_flag(args, "t", "--test") or _has_flag(args, "l", "--list")
    if base == "curl":
        write_flags = {"-o", "--output", "-O", "--remote-name", "-T", "--upload-file", "-d", "--data", "--data-raw", "--data-binary", "--data-urlencode", "-F", "--form", "-X", "--request"}
        for a in args:
            if a in write_flags or a.startswith(("--output=", "--upload-file=", "--data=", "--request=", "-o", "-O")):
                return False
        return True
    if base == "wget":
        for i, a in enumerate(args):
            if a == "--spider" or a == "-O-" or a.endswith("O-") or (a == "-O" and i + 1 < len(args) and args[i + 1] == "-"):
                return True
        return False
    if base == "git":
        sub = _first_subcommand(args)
        if sub == "branch":
            if any(a in {"-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy", "-f", "--force"} for a in args):
                return False
            list_flags = {"-l", "--list", "--contains", "--no-contains", "--merged", "--no-merged", "--points-at", "--show-current"}
            return not _non_option_args(args) or any(a in list_flags for a in args)
        if sub == "remote":
            return not any(a in {"add", "remove", "rm", "rename", "set-url", "prune", "update", "set-head", "set-branches"} for a in args)
        if sub == "tag":
            if any(a in {"-d", "--delete", "-a", "-s", "-f", "--force", "-m", "--message", "-u", "--local-user", "-F", "--file"} for a in args):
                return False
            list_flags = {"-l", "--list", "--contains", "--no-contains", "--merged", "--no-merged", "--points-at"}
            return not _non_option_args(args) or any(a in list_flags for a in args)
        if sub == "config":
            return any(a in {"--get", "--get-all", "--list", "-l", "--show-origin"} for a in args)
        if sub == "stash":
            return any(a in {"list", "show"} for a in args)
        return sub in _GIT_READ_ONLY
    if base == "date":
        return not any(a in {"-s", "--set"} or a.startswith("--set=") for a in args)
    if base == "hostname":
        read_flags = {"-f", "--fqdn", "-s", "--short", "-I", "--all-ip-addresses", "-i", "--ip-address", "-d", "--domain", "-A", "--all-fqdns"}
        return not _non_option_args(args) or any(a in read_flags for a in args)
    if base == "dmesg":
        return not any(a in {"-C", "--clear", "-c", "--read-clear", "-n", "--console-level"} for a in args)
    if base == "sysctl":
        return not any(a in {"-w", "--write", "-p", "--load", "--system"} or "=" in a for a in args)
    if base == "modprobe":
        return any(a in {"-n", "--dry-run", "-c", "--showconfig", "--show-depends", "-D"} for a in args)
    if base == "mount":
        return not _non_option_args(args) or (len(args) == 1 and args[0] in {"-l", "--show-labels"})
    if base == "umount":
        return False
    if base == "ip":
        if not args:
            return True
        mutating = {"set", "add", "del", "delete", "change", "replace", "append", "flush", "up", "down", "attach", "detach"}
        return not any(a in mutating for a in args)
    if base == "nmcli":
        if not args:
            return True
        mutating = {"modify", "up", "down", "connect", "disconnect", "add", "delete", "reload", "load", "on", "off", "set", "rescan", "clone"}
        return not any(a in mutating for a in args)
    if base == "resolvectl":
        return not any(a in {"flush-caches", "reset-server-features", "reset-statistics", "log-level", "set-link"} for a in args)
    if base == "ufw":
        if not args:
            return True
        if args[0] == "status" or args[0] == "show":
            return True
        if args[0] == "app" and "list" in args:
            return True
        return False
    if base == "firewall-cmd":
        read_prefixes = ("--list", "--get", "--query")
        read_exact = {"--state", "--version", "--help"}
        has_read = any(a.startswith(read_prefixes) or a in read_exact for a in args)
        has_write = any(
            a.startswith(("--add", "--remove", "--set", "--change", "--reload", "--complete", "--runtime-to-permanent"))
            and not a.startswith(("--get", "--list", "--query"))
            for a in args
        )
        return has_read and not has_write
    if base in {"iptables", "ip6tables"}:
        mutating = {"-A", "-D", "-I", "-R", "-F", "-P", "-N", "-X", "-Z", "--append", "--delete", "--insert", "--replace", "--flush", "--policy", "--new-chain", "--delete-chain", "--zero"}
        listing = any(
            a in {"-L", "--list", "--list-rules", "-S"}
            or (len(a) > 1 and a[0] == "-" and not a.startswith("--") and any(ch in a[1:] for ch in "LS"))
            for a in args
        )
        return listing and not any(a in mutating for a in args)
    if base == "nft":
        if args[:1] == ["list"]:
            return True
        return "list" in args and any(a in {"-a", "--handle"} for a in args)
    if base in {"loginctl", "timedatectl", "hostnamectl", "localectl"}:
        sub = _first_subcommand(args)
        if base == "loginctl":
            modifying = {"terminate-session", "terminate-user", "terminate-seat", "kill-session", "kill-user", "lock-session", "unlock-session", "flush-caches", "enable-linger", "disable-linger", "set-user-linger", "attach", "poweroff", "reboot", "suspend", "hibernate"}
            return sub is None or sub not in modifying
        if sub is None:
            return True
        return not sub.startswith("set-") and sub not in {"reboot", "poweroff", "halt", "suspend", "hibernate", "rescue", "emergency", "kexec"}
    if base == "crontab":
        return any(a in {"-l", "--list"} for a in args)
    if base in {"kill", "pkill", "killall"}:
        return not args
    return None


def _redirection_risk(command: str) -> Risk:
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return Risk.READ_ONLY
    write_ops = {">", ">>", ">|", "&>", "&>>", ">&"}
    risk = Risk.READ_ONLY
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in write_ops or tok in _REDIR_OPS:
            target = tokens[i + 1] if i + 1 < len(tokens) else ""
            if tok in write_ops:
                if target.startswith("&") or target.isdigit() or target == "(":
                    pass
                elif target.startswith("/dev/"):
                    if _BLOCK_DEVICE_RE.match(target):
                        return Risk.DESTRUCTIVE
                elif target:
                    value = _norm_target(target)
                    if _CRITICAL_SYSTEM_PATH_RE.match(value):
                        risk = max(risk, Risk.DESTRUCTIVE)
                    elif target not in {"/dev/null", "/dev/zero", "/dev/stdout", "/dev/stderr"}:
                        risk = max(risk, Risk.MODIFIES)
            i += 2 if i + 1 < len(tokens) and tokens[i + 1] not in _SEPARATORS else 1
            continue
        i += 1
    return risk


def _segment_risk(base: str, args: list[str], elevated: bool) -> Risk:
    if base in {"shutdown", "reboot", "poweroff", "halt", "telinit"}:
        return Risk.DESTRUCTIVE
    if base == "init" and args and args[0] in {"0", "6"}:
        return Risk.DESTRUCTIVE
    if base == "rm":
        if any(a in {"--help", "--version"} for a in args):
            return Risk.READ_ONLY
        if _is_recursive(args):
            return Risk.DESTRUCTIVE
        if any(_is_critical_target(t) for t in _non_option_args(args)):
            return Risk.DESTRUCTIVE
        return Risk.MODIFIES
    if base in {"chmod", "chown", "chgrp", "setfacl", "chattr"}:
        if any(a in {"--help", "--version"} for a in args):
            return Risk.READ_ONLY
        if _is_recursive(args):
            return Risk.DESTRUCTIVE
        return Risk.MODIFIES
    if base == "find":
        if "-delete" in args:
            return Risk.DESTRUCTIVE
        if any(a in {"-exec", "-execdir", "-ok", "-okdir"} for a in args):
            if any(a.rsplit("/", 1)[-1] == "rm" for a in args) and _is_recursive(args):
                return Risk.DESTRUCTIVE
            return Risk.MODIFIES
        if any(a in {"-fprint", "-fprint0", "-fprintf", "-fls"} for a in args):
            return Risk.MODIFIES
        return Risk.READ_ONLY
    if base in {"fdisk", "sfdisk", "cfdisk", "gdisk", "sgdisk", "parted"}:
        return Risk.READ_ONLY if _partition_tool_is_listing(base, args) else Risk.DESTRUCTIVE
    if base in {"mkfs", "wipefs", "shred", "mke2fs", "mkdosfs", "mkntfs", "mkswap", "blkdiscard", "mkexfatfs"} or base.startswith("mkfs."):
        if base == "wipefs" and (_has_flag(args, "n", "--no-act") or any(a in {"--help", "--version"} for a in args)):
            return Risk.READ_ONLY
        if base != "shred" and any(a in {"--help", "--version"} for a in args):
            return Risk.READ_ONLY
        return Risk.DESTRUCTIVE
    if base == "dd":
        if any(a in {"--help", "--version"} for a in args):
            return Risk.READ_ONLY
        outs = [a[3:] for a in args if a.startswith("of=")]
        if not outs or all(o == "/dev/null" for o in outs):
            return Risk.READ_ONLY
        if any(o.startswith("/dev/") for o in outs):
            return Risk.DESTRUCTIVE
        return Risk.MODIFIES
    if base == "systemctl":
        sub = _first_subcommand(args)
        if sub in {"poweroff", "reboot", "halt", "kexec", "soft-reboot", "rescue", "emergency", "suspend", "hibernate", "hybrid-sleep"}:
            return Risk.DESTRUCTIVE
    if base in {"kill", "pkill", "killall"} and args:
        sigkill = any(a in {"-9", "-KILL", "-SIGKILL", "--signal=KILL", "--signal=9"} for a in args) or (
            "-s" in args and "KILL" in " ".join(args).upper()
        )
        if sigkill:
            return Risk.DESTRUCTIVE
        return Risk.MODIFIES
    if base == "git":
        sub = _first_subcommand(args)
        if sub == "reset" and "--hard" in args:
            return Risk.DESTRUCTIVE
        if sub == "clean" and any(len(a) > 1 and a[0] == "-" and not a.startswith("--") and "f" in a[1:] for a in args):
            return Risk.DESTRUCTIVE
        if sub == "push" and any(a in {"-f", "--force", "--force-with-lease"} for a in args):
            return Risk.DESTRUCTIVE
    if base == "tar" and "--delete" in args:
        return Risk.DESTRUCTIVE

    rule = _readonly_by_rule(base, args)
    if rule is True:
        risk = Risk.READ_ONLY
    elif rule is False:
        risk = Risk.MODIFIES
    elif base in _PASSIVE_BINARIES:
        risk = Risk.READ_ONLY
    else:
        risk = Risk.MODIFIES
    if elevated and risk == Risk.READ_ONLY:
        risk = Risk.MODIFIES
    return risk


def classify_risk(command: str) -> Risk:
    """Classify a command deterministically (READ_ONLY < MODIFIES < DESTRUCTIVE)."""
    text = command.strip()
    if not text:
        return Risk.READ_ONLY
    if block_reason(text, for_execution=False):
        return Risk.DESTRUCTIVE

    risk = _redirection_risk(text)
    segments = _split_segments(text)
    if segments is None:
        return Risk.MODIFIES
    for segment in segments:
        inner, elevated = _strip_wrappers(segment)
        if not inner:
            if elevated:
                risk = max(risk, Risk.MODIFIES)
            continue
        base = inner[0].rsplit("/", 1)[-1].lower()
        risk = max(risk, _segment_risk(base, inner[1:], elevated))
    return risk


def merge_risk(model_risk: object, command: str) -> Risk:
    """Combine the model's advisory label with deterministic classification."""
    deterministic = classify_risk(command)
    if not command.strip():
        return Risk.READ_ONLY
    advisory = Risk.parse(model_risk)
    return max(deterministic, advisory)


def execute_command(command: str) -> int:
    """Run an approved command line through bash, inheriting the terminal."""
    try:
        completed = subprocess.run(
            ["bash", "--noprofile", "--norc", "-c", command],
            check=False,
        )
    except FileNotFoundError:
        return 127
    except KeyboardInterrupt:
        return 130
    return completed.returncode
