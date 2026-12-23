"""Prompt construction, model response validation, and distro-aware cleanup."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .distro import DistroInfo
from .errors import ModelResponseError
from .knowledge import Reference, reference_block, select_references
from .model import ModelInfo, discover_model
from .runtime import ChatResult, LlamaConnection
from .safety import Risk, block_reason, classify_risk, merge_risk

NINO_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "nino_response",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "command": {"type": "string"},
                "risk": {
                    "type": "string",
                    "enum": ["read-only", "modifies-system", "destructive"],
                },
                "why": {"type": "string"},
            },
            "required": ["answer", "command", "risk", "why"],
            "additionalProperties": False,
        },
    },
}

MAX_INPUT_CHARS = {"ask": 2000, "explain": 2000, "fix": 6000}
MAX_ATTEMPTS = 2

_FOREIGN_MANAGERS = {
    "apt": "pacman -S",
    "apt-get": "pacman",
    "apt-cache": "pacman",
    "dpkg": "pacman",
    "dnf": "pacman",
    "yum": "pacman",
    "zypper": "pacman",
    "apk": "pacman",
    "rpm": "pacman",
    "snap": "pacman",
    "xbps-install": "pacman",
    "emerge": "pacman",
}
_SHELLY_RE = re.compile(r"[|;<>`$()\n]")
_FOREIGN_START_RE = re.compile(
    r"^\s*(?:sudo\s+(?:-[A-Za-z]+\s+)*)?(apt-get|apt-cache|apt|dpkg|dnf|yum|zypper|apk|rpm|snap|xbps-install|emerge)\b"
)


@dataclass(frozen=True)
class ParsedResponse:
    answer: str
    command: str
    risk: str
    why: str


@dataclass
class NinoAnswer:
    mode: str
    answer: str
    command: str
    risk: Risk
    why: str
    distro: DistroInfo
    blocked: str | None = None
    adjustment: str | None = None
    command_before_adjustment: str | None = None
    model_risk: str = "read-only"
    references: tuple[str, ...] = ()
    elapsed: float = 0.0
    startup: float = 0.0
    generation: float = 0.0
    timings: dict[str, Any] = field(default_factory=dict)
    model_path: str = ""
    runtime: str = ""
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "answer": self.answer,
            "command": self.command,
            "risk": self.risk.label,
            "why": self.why,
            "blocked": self.blocked,
            "adjusted": self.adjustment,
            "version": __version__,
            "distro": {
                "id": self.distro.id,
                "name": self.distro.name,
                "pretty_name": self.distro.pretty_name,
                "family": self.distro.family,
                "package_manager": self.distro.package_manager,
                "aur_helpers": list(self.distro.aur_helpers),
            },
            "references": list(self.references),
            "elapsed_s": round(self.elapsed, 2),
        }


# -------------------------------------------------------------- prompt pieces

_SYSTEM_PROMPT = """You are Nino, a concise, accurate Linux terminal assistant.

Rules:
- Trust the distro context and Verified reference over your own guesses. On Arch/CachyOS use pacman; NEVER apt/dpkg/dnf/yum/zypper/rpm/snap. Never invent AUR helpers or package names.
- answer: at most 35 words and 2 short sentences. For explain, give the purpose and each main flag. Don't describe what an app is, invent permission details, or claim a command ran.
- command: ONE single-line shell command, no markdown or <placeholders>, else "". For explain use "" unless correcting.
- risk: "read-only" (inspects), "modifies-system" (installs/edits/starts/stops services/kills), "destructive" (deletes/formats/reboots).
- why: at most 15 words on what the command does or its caveat; "" if command "".
Return ONLY JSON with keys: {"answer":"...","command":"...","risk":"...","why":"..."}"""


def truncate_input(text: str, mode: str) -> str:
    limit = MAX_INPUT_CHARS.get(mode, 4000)
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "\n...[truncated]"


def build_messages(
    mode: str,
    text: str,
    distro: DistroInfo,
    refs: list[Reference],
    *,
    failed_command: str | None = None,
) -> list[dict[str, str]]:
    context = distro.prompt_context()
    if mode == "fix" and failed_command:
        context += f" Failed command (if known): {failed_command.strip()[:500]}."
    system = _SYSTEM_PROMPT + "\n\nDistro context: " + context
    block = reference_block(refs)
    if block:
        system += "\n\n" + block

    payload = truncate_input(text, mode)
    if mode == "ask":
        user = payload + ("\nInclude the best command when one helps." if payload else "")
    elif mode == "explain":
        user = (
            "Explain this shell command: purpose, main flags/arguments, caveat. "
            'Use command "" unless correcting it.\n'
            "Command: " + payload
        )
    elif mode == "fix":
        user = (
            "Diagnose this terminal error: likely cause and safest fix. "
            "Nino runs commands locally; a remote-host fix must be described in answer, not offered as the command. "
            "If the failed command is unknown, prefer a read-only diagnostic.\n"
            "Failed command: " + ((failed_command or "").strip()[:500] or "unknown") + "\n"
            "Output:\n" + payload
        )
    else:  # pragma: no cover - guarded by CLI
        raise ValueError(f"unknown mode: {mode}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --------------------------------------------------------------- parsing

def _strip_fences(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    return value


def parse_model_content(content: str) -> ParsedResponse:
    text = _strip_fences(content)
    if not text:
        raise ModelResponseError("The local model returned an empty response.")
    obj: Any
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise ModelResponseError("The local model did not return a JSON object.")
        try:
            obj = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ModelResponseError(f"The local model returned invalid JSON: {exc.msg}.") from exc
    if not isinstance(obj, dict):
        raise ModelResponseError("The local model's JSON response was not an object.")

    answer = obj.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise ModelResponseError("The local model's response had no answer text.")
    command = obj.get("command", "")
    why = obj.get("why", "")
    risk = obj.get("risk", "modifies-system")
    command = clean_command(command) if isinstance(command, str) else ""
    why = " ".join(why.split()) if isinstance(why, str) else ""
    risk = risk.strip().lower() if isinstance(risk, str) and risk.strip() else "modifies-system"
    if risk not in {"read-only", "modifies-system", "destructive"}:
        risk = "modifies-system"
    return ParsedResponse(answer=" ".join(answer.strip().split()), command=command, risk=risk, why=why)


def clean_command(raw: str) -> str:
    value = _strip_fences(raw).strip()
    # Strip inline code wrapping only when it wraps the whole command.
    if len(value) >= 2 and value.startswith("`") and value.endswith("`"):
        ticks = len(value) - len(value.lstrip("`"))
        if ticks == len(value) - len(value.rstrip("`")):
            value = value[ticks:-ticks].strip()
    if value.startswith("$ "):
        value = value[2:].strip()
    return value


# -------------------------------------------------- distro-aware command gate

def _parse_simple(segment: str) -> tuple[str | None, list[str], bool]:
    """Return (foreign manager, tokens, elevated) if the segment is a simple command."""
    try:
        tokens = shlex.split(segment)
    except ValueError:
        tokens = []
    if not tokens:
        match = _FOREIGN_START_RE.match(segment)
        return (match.group(1) if match else None), [], False
    elevated = False
    idx = 0
    while idx < len(tokens) and tokens[idx] in {"sudo", "doas"}:
        elevated = True
        idx += 1
        # Skip simple sudo options such as -n, -E, -H, --.
        while idx < len(tokens) and tokens[idx].startswith("-"):
            if tokens[idx] == "--":
                idx += 1
                break
            idx += 1
    if idx >= len(tokens):
        return None, tokens, elevated
    manager = tokens[idx].rsplit("/", 1)[-1].lower()
    if manager not in _FOREIGN_MANAGERS:
        return None, tokens, elevated
    return manager, tokens[idx + 1 :], elevated


def _find_subcommand(rest: list[str]) -> tuple[str | None, int]:
    for i, token in enumerate(rest):
        if not token.startswith("-"):
            return token.lower(), i
    return None, -1


def _rewrite_simple(segment: str) -> tuple[str, bool, str | None, bool]:
    """Rewrite a simple foreign package-manager command for Arch/CachyOS.

    Returns (new_segment, changed, unrewritable_manager, saw_foreign_manager).
    """
    manager, rest, elevated = _parse_simple(segment)
    if manager is None:
        return segment, False, None, False

    # Shell syntax we do not rewrite safely: report as foreign so the caller
    # can discard it rather than offer an apt/dnf command on Arch.
    if any(ch in segment for ch in "|`$()<>\n;&"):
        return segment, False, manager, True

    sub, pos = _find_subcommand(rest)
    args = rest[pos + 1 :] if pos >= 0 else []
    pkgs = [a for a in args if not a.startswith("-")]
    new: list[str] | None = None

    if manager in {"apt", "apt-get"}:
        if sub in {"update", "upgrade", "full-upgrade", "dist-upgrade"}:
            new = ["pacman", "-Syu"]
        elif sub == "install" and pkgs:
            new = ["pacman", "-S", *pkgs]
        elif sub in {"remove", "purge"} and pkgs:
            new = ["pacman", "-Rns", *pkgs]
        elif sub == "search" and pkgs:
            new = ["pacman", "-Ss", *pkgs]
        elif sub == "show" and pkgs:
            new = ["pacman", "-Si", *pkgs]
        elif sub == "list":
            if "--installed" in args:
                new = ["pacman", "-Q"]
            elif "--upgradable" in args:
                new = ["pacman", "-Qu"]
    elif manager == "apt-cache":
        if sub == "search" and pkgs:
            new = ["pacman", "-Ss", *pkgs]
        elif sub == "show" and pkgs:
            new = ["pacman", "-Si", *pkgs]
    elif manager in {"dnf", "yum"}:
        if sub == "install" and pkgs:
            new = ["pacman", "-S", *pkgs]
        elif sub in {"remove", "erase"} and pkgs:
            new = ["pacman", "-Rns", *pkgs]
        elif sub == "search" and pkgs:
            new = ["pacman", "-Ss", *pkgs]
        elif sub == "info" and pkgs:
            new = ["pacman", "-Si", *pkgs]
        elif sub in {"update", "upgrade"}:
            new = ["pacman", "-Syu"]
        elif sub == "list" and "installed" in args:
            new = ["pacman", "-Q"]
    elif manager == "zypper":
        if sub in {"install", "in"} and pkgs:
            new = ["pacman", "-S", *pkgs]
        elif sub in {"remove", "rm"} and pkgs:
            new = ["pacman", "-Rns", *pkgs]
        elif sub in {"search", "se"} and pkgs:
            new = ["pacman", "-Ss", *pkgs]
        elif sub in {"info", "if"} and pkgs:
            new = ["pacman", "-Si", *pkgs]
        elif sub in {"refresh", "ref", "update", "up", "dup", "dist-upgrade"}:
            new = ["pacman", "-Syu"]
    elif manager == "apk":
        if sub == "add" and pkgs:
            new = ["pacman", "-S", *pkgs]
        elif sub == "del" and pkgs:
            new = ["pacman", "-Rns", *pkgs]
        elif sub in {"update", "upgrade"}:
            new = ["pacman", "-Syu"]
        elif sub == "search" and pkgs:
            new = ["pacman", "-Ss", *pkgs]
        elif sub == "info" and pkgs:
            new = ["pacman", "-Si", *pkgs]
    elif manager == "rpm":
        flags = [a for a in rest if a.startswith("-")]
        pkgs = [a for a in rest if not a.startswith("-")]
        if ("-qa" in rest or ("-q" in flags and "-a" in flags) or "--query" in rest) and not pkgs:
            new = ["pacman", "-Q"]
        elif "-ql" in flags and pkgs:
            new = ["pacman", "-Ql", pkgs[0]]
    elif manager == "snap":
        if sub == "list":
            new = ["pacman", "-Q"]
    elif manager == "xbps-install":
        # No subcommand: `xbps-install [-S] pkg`
        install_flags = {"-S", "-u", "-y", "-f", "-R"}
        packages = [a for a in rest if not a.startswith("-")]
        if packages:
            new = ["pacman", "-S", *packages]
        elif any(a in install_flags for a in rest):
            new = ["pacman", "-Syu"]
    elif manager == "emerge":
        action = rest[0] if rest else None
        packages = [a for a in rest[1:] if not a.startswith("-")]
        if action in {"-s", "--search", "-S", "--searchdesc"} and packages:
            new = ["pacman", "-Ss", *packages]
        elif action in {"-C", "--unmerge"} and packages:
            new = ["pacman", "-Rns", *packages]
    if new is None:
        return segment, False, manager, True

    # A new pacman command: add sudo for modifying operations and drop sudo for
    # read-only queries (even if the original foreign command used sudo).
    modifying = any(flag in new for flag in ("-S", "-Rns", "-Syu"))
    if modifying:
        new = ["sudo", *new]
    elif not modifying and new and new[0] == "sudo":
        new = new[1:]
    return shlex.join(new), True, None, True


def normalize_for_distro(command: str, distro: DistroInfo) -> tuple[str, str | None]:
    """Convert or discard foreign package-manager commands on Arch/CachyOS."""
    original = command.strip()
    if not original or not distro.is_arch:
        return original, None

    # Handle simple `&&` chains, e.g. `sudo apt update && sudo apt install htop`.
    if "&&" in original and not any(ch in original for ch in "|;<>`$()\n\"'"):
        parts = [p.strip() for p in original.split("&&") if p.strip()]
        rewritten: list[str] = []
        changed = False
        saw = False
        for part in parts:
            new_part, part_changed, bad, part_saw = _rewrite_simple(part)
            if bad:
                return "", f"Discarded an unsupported {bad} command: not valid on {distro.label}."
            changed = changed or part_changed
            saw = saw or part_saw
            rewritten.append(new_part)
        if changed:
            return " && ".join(rewritten), f"Adjusted for {distro.label}: converted package-manager commands to pacman."
        return original, None

    new, changed, bad, saw = _rewrite_simple(original)
    if bad:
        return "", f"Discarded an unsupported {bad} command: not valid on {distro.label}."
    if changed:
        return new, f"Adjusted for {distro.label}: converted package-manager command to pacman."
    return original, None


# ------------------------------------------------------- privilege adjustment

# Arch commands that must run as root when they make changes. Read-only uses
# (e.g. `pacman -Ss`, `systemctl status`, `pkgfile -b`) are left untouched.
_ARCH_PRIVILEGED_BASES = {
    "pacman",
    "paccache",
    "chwd",
    "cachyos-rate-mirrors",
    "reflector",
    "pkgfile",
    "systemctl",
    "journalctl",
    "mkinitcpio",
    "grub-mkconfig",
}


def _needs_sudo_arch(part: str) -> bool:
    try:
        tokens = shlex.split(part)
    except ValueError:
        return False
    if not tokens:
        return False
    base = tokens[0].rsplit("/", 1)[-1].lower()
    if base in {"sudo", "doas"} or base not in _ARCH_PRIVILEGED_BASES:
        return False
    if "--user" in tokens and base in {"systemctl", "journalctl"}:
        return False
    # Deterministic read-only analysis on the unprivileged command: only
    # commands that modify the system get sudo prepended.
    return classify_risk(part) == Risk.MODIFIES


def ensure_privileges(command: str, distro: DistroInfo) -> tuple[str, str | None]:
    """Prepend sudo to known Arch admin commands that need root when missing."""
    text = command.strip()
    if not text or not distro.is_arch:
        return command, None
    if not any(ch in text for ch in "|;`$()<>\n"):
        if "&&" in text:
            parts = [p.strip() for p in text.split("&&")]
            if any(not p or any(ch in p for ch in "&") for p in parts):
                return command, None
            out: list[str] = []
            changed = False
            for part in parts:
                new = f"sudo {part}" if _needs_sudo_arch(part) else part
                changed = changed or new != part
                out.append(new)
            if changed:
                return " && ".join(out), "Added sudo for commands that need root."
            return command, None
        if _needs_sudo_arch(text):
            return f"sudo {text}", "Added sudo for a command that needs root."
    return command, None


_LOCK_CONTEXT_RE = re.compile(
    r"unable to lock database|could not lock database|failed to synchronize all databases|\bdb\.lck\b",
    re.IGNORECASE,
)
_LOCK_RM_RE = re.compile(r"\brm\b[^;&|]*/var/lib/pacman/db\.lck\b", re.IGNORECASE)

_LIBRARY_ERROR_RE = re.compile(
    r"cannot open shared object file|error while loading shared libraries|"
    r"missing shared librar|could not open shared object",
    re.IGNORECASE,
)
# Common Arch package ownership for very common missing shared libraries.
_KNOWN_LIBRARY_PACKAGES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\blibssl\.so|libcrypto\.so", re.IGNORECASE), "openssl"),
    (re.compile(r"\blibcurl\.so", re.IGNORECASE), "curl"),
    (re.compile(r"\blibstdc\+\+\.so", re.IGNORECASE), "gcc-libs"),
    (re.compile(r"\blibz\.so(?:\.\d+)?\b", re.IGNORECASE), "zlib"),
)


def _known_arch_library_fix(
    mode: str, raw: str, parsed: ParsedResponse, distro: DistroInfo
) -> ParsedResponse | None:
    """Supply the verified Arch package command when the model omitted it."""
    if mode != "fix" or parsed.command or not distro.is_arch:
        return None
    if not _LIBRARY_ERROR_RE.search(raw):
        return None
    for pattern, package in _KNOWN_LIBRARY_PACKAGES:
        if pattern.search(raw):
            return ParsedResponse(
                answer=parsed.answer,
                command=f"sudo pacman -S {package}",
                risk="modifies-system",
                why=f"Installs {package}, which provides the missing shared library.",
            )
    return None


def _is_local_sshd_action(command: str) -> bool:
    """True for `systemctl enable/start/restart sshd` meant for another host."""
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    idx = 0
    while idx < len(tokens) and tokens[idx] in {"sudo", "doas"}:
        idx += 1
    if idx >= len(tokens):
        return False
    base = tokens[idx].rsplit("/", 1)[-1].lower()
    if base != "systemctl":
        return False
    rest = [t.lower() for t in tokens[idx + 1 :]]
    if any(t in {"-h", "--host"} for t in rest):
        return False
    verbs = {"enable", "start", "restart", "reload", "reload-or-restart", "try-restart"}
    units = {"sshd", "sshd.service", "ssh", "ssh.service"}
    return any(t in verbs for t in rest) and any(t in units for t in rest)


# ------------------------------------------------------------ main entrypoints

def repair_incomplete_command(command: str, distro: DistroInfo) -> tuple[str, str | None]:
    """Fix commands that are known to be incomplete on Arch/CachyOS."""
    text = command.strip()
    if not text or not distro.is_arch:
        return command, None
    try:
        tokens = shlex.split(text)
    except ValueError:
        return command, None
    idx = 0
    prefix: list[str] = []
    while idx < len(tokens) and tokens[idx] in {"sudo", "doas"}:
        prefix.append(tokens[idx])
        idx += 1
    if idx >= len(tokens):
        return command, None
    base = tokens[idx].rsplit("/", 1)[-1].lower()
    rest = tokens[idx + 1 :]
    # `chwd -i` / `chwd --install` requires a profile name. With no profile
    # argument, use the documented auto-detecting install instead.
    if base == "chwd" and rest in (["-i"], ["--install"]) and distro.has_tool("chwd"):
        return (
            shlex.join([*prefix, "chwd", "-a"]),
            "Used chwd -a because -i requires a profile name.",
        )
    return command, None


def _with_distro_adjustment(
    parsed: ParsedResponse, distro: DistroInfo
) -> tuple[ParsedResponse, str | None, str | None]:
    before = parsed.command
    after, note = normalize_for_distro(before, distro)
    notes = [note] if note else []
    if after:
        repaired, repair_note = repair_incomplete_command(after, distro)
        if repair_note and repaired != after:
            after = repaired
            notes.append(repair_note)
        privileged, priv_note = ensure_privileges(after, distro)
        if priv_note and privileged != after:
            after = privileged
            notes.append(priv_note)
    if not notes:
        return parsed, None, None
    note = " ".join(notes)
    answer = parsed.answer
    if before and before in answer:
        if after:
            answer = answer.replace(before, after)
        else:
            answer = answer.replace(before, "(unsupported command)")
    why = parsed.why if after else ""
    return (
        ParsedResponse(answer=answer, command=after, risk=parsed.risk, why=why),
        note,
        before if before != after else None,
    )


def generate_answer(
    client: LlamaConnection,
    mode: str,
    text: str,
    distro: DistroInfo,
    *,
    failed_command: str | None = None,
    max_tokens: int = 260,
    temperature: float | None = None,
) -> NinoAnswer:
    """Ask the local model, validate its JSON, and apply deterministic safety."""
    raw_for_refs = text
    if mode == "fix" and failed_command:
        raw_for_refs = failed_command + "\n" + text
    refs = select_references(mode, raw_for_refs, distro)
    messages = build_messages(mode, text, distro, refs, failed_command=failed_command)

    result: ChatResult | None = None
    parsed: ParsedResponse | None = None
    attempts = 0
    last_error: ModelResponseError | None = None
    for attempt in range(MAX_ATTEMPTS):
        attempts = attempt + 1
        try:
            result = client.chat(
                messages,
                schema=NINO_SCHEMA,
                max_tokens=max_tokens + attempt * 120,
                temperature=temperature,
            )
            parsed = parse_model_content(result.content)
            break
        except ModelResponseError as exc:
            last_error = exc
            messages = list(messages)
            messages.append(
                {
                    "role": "user",
                    "content": "Your previous reply was not usable. Reply with ONLY the compact JSON object now, using the required keys.",
                }
            )
    if parsed is None:
        detail = str(last_error) if last_error else "unknown error"
        raise ModelResponseError(f"{detail} Try again or run `nino doctor --test`.")
    assert result is not None
    original_command = parsed.command
    extra_notes: list[str] = []

    # In explain mode the model sometimes repeats the input as a suggested
    # command. Explaining a command should not offer to run it.
    if mode == "explain" and parsed.command:
        normalized_input = " ".join(text.strip().split())
        if " ".join(parsed.command.split()) == normalized_input:
            parsed = ParsedResponse(
                answer=parsed.answer, command="", risk=parsed.risk, why=""
            )

    # Connection refused for SSH means the remote host is not listening. If the
    # model offers the remote `systemctl` command, keep its explanation but do
    # not offer to run it on this machine.
    if (
        mode == "fix"
        and parsed.command
        and "connection refused" in raw_for_refs.lower()
        and _is_local_sshd_action(parsed.command)
    ):
        answer = parsed.answer.rstrip()
        if "remote" not in answer.lower():
            answer += " Run it on the remote host, not locally."
        parsed = ParsedResponse(
            answer=answer, command="", risk=parsed.risk, why=""
        )
        extra_notes.append("Omitted the remote sshd command; it must run on the remote host.")

    # Never suggest deleting pacman's lock while a transaction could be active:
    # always start with the read-only check.
    if parsed.command and _LOCK_CONTEXT_RE.search(raw_for_refs) and _LOCK_RM_RE.search(parsed.command):
        parsed = ParsedResponse(
            answer=(
                "First check no pacman transaction is running with `pgrep -a pacman`. "
                "If it prints nothing, remove the stale lock with `sudo rm /var/lib/pacman/db.lck`, then retry."
            ),
            command="pgrep -a pacman",
            risk="read-only",
            why="Shows whether a pacman process is still running; safe read-only check.",
        )
        extra_notes.append("Replaced direct lock removal with the read-only check first.")

    # Missing shared libraries have deterministic Arch package owners. If the
    # model only described the fix in prose, offer the verified command.
    if mode == "fix" and not parsed.command:
        fallback = _known_arch_library_fix(mode, raw_for_refs, parsed, distro)
        if fallback is not None:
            parsed = fallback
            extra_notes.append("Offered the verified package command for the missing shared library.")

    parsed, adjustment, before = _with_distro_adjustment(parsed, distro)
    if extra_notes:
        adjustment = " ".join(extra_notes + ([adjustment] if adjustment else []))
        if original_command != parsed.command:
            before = original_command
    command = parsed.command

    # Explain mode should describe the given command, not suggest running it again.
    if mode == "explain" and command:
        if " ".join(command.strip().split()) == " ".join(text.strip().split()):
            command = ""

    risk = merge_risk(parsed.risk, command) if command else Risk.READ_ONLY
    blocked = block_reason(command, for_execution=True) if command else None
    why = parsed.why if command else ""
    return NinoAnswer(
        mode=mode,
        answer=parsed.answer.strip(),
        command=command,
        risk=risk,
        why=why,
        distro=distro,
        blocked=blocked,
        adjustment=adjustment,
        command_before_adjustment=before,
        model_risk=parsed.risk,
        references=tuple(ref.id for ref in refs),
        elapsed=result.startup + result.elapsed,
        startup=result.startup,
        generation=result.elapsed,
        timings=dict(result.timings),
        model_path=str(client.model.path),
        runtime=client.server_source,
        attempts=attempts,
    )


def answer_question(
    settings: Any,
    mode: str,
    text: str,
    distro: DistroInfo,
    *,
    failed_command: str | None = None,
    model: ModelInfo | None = None,
) -> NinoAnswer:
    """Full on-demand path: discover model, start runtime, answer, tear down."""
    info = model or discover_model(settings.model)
    with LlamaConnection(settings, info) as client:
        return generate_answer(
            client,
            mode,
            text,
            distro,
            failed_command=failed_command,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
        )
