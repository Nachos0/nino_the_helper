"""Prompt construction, model response validation, and distro-aware cleanup."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable

from . import __version__
from .distro import DistroInfo
from .errors import ModelResponseError
from .knowledge import Reference, reference_block, select_references
from .model import ModelInfo, discover_model
from .runtime import ChatResult, LlamaConnection
from .safety import Risk, block_reason, merge_risk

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

# Kept small for fast local responses on small CPUs.
MAX_INPUT_CHARS = {"ask": 900, "explain": 600, "fix": 2200}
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
    reused_warm: bool = False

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
            "startup_s": round(self.startup, 2),
            "generation_s": round(self.generation, 2),
            "reused_warm": self.reused_warm,
        }


_SYSTEM_PROMPT = """You are Nino, a fast local Linux terminal assistant. Be short and correct.

Rules:
- Trust Distro context and Verified reference. On Arch/CachyOS use pacman; NEVER apt/dpkg/dnf/yum/zypper/rpm/snap. Never invent AUR helpers.
- answer: <= 28 words, 1-2 short sentences. explain = purpose + main flags. Do not invent details.
- command: ONE single-line shell command, no markdown/<placeholders>, else "". For explain use "" unless correcting.
- risk: read-only | modifies-system | destructive.
- why: <= 12 words; "" if command "".
Return ONLY JSON: {"answer":"...","command":"...","risk":"...","why":"..."}"""


def truncate_input(text: str, mode: str) -> str:
    limit = MAX_INPUT_CHARS.get(mode, 2000)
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
        context += f" Failed command: {failed_command.strip()[:240]}."
    system = _SYSTEM_PROMPT + "\n\nDistro context: " + context
    block = reference_block(refs)
    if block:
        system += "\n\n" + block

    payload = truncate_input(text, mode)
    if mode == "ask":
        user = payload
    elif mode == "explain":
        user = "Explain command (purpose + main flags). Command: " + payload
    elif mode == "fix":
        user = (
            "Diagnose error and give safest fix. Remote-host fixes stay in answer, not command. "
            "If failed command unknown, prefer read-only diagnostic.\n"
            "Failed command: " + ((failed_command or "").strip()[:240] or "unknown") + "\n"
            "Output:\n" + payload
        )
    else:
        raise ValueError(f"unknown mode: {mode}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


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
    if len(value) >= 2 and value.startswith("`") and value.endswith("`"):
        ticks = len(value) - len(value.lstrip("`"))
        if ticks == len(value) - len(value.rstrip("`")):
            value = value[ticks:-ticks].strip()
    if value.startswith("$ "):
        value = value[2:].strip()
    return value


def _parse_simple(segment: str) -> tuple[str | None, list[str], bool]:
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
    manager, rest, elevated = _parse_simple(segment)
    if manager is None:
        return segment, False, None, False
    if "|" in segment or "`" in segment or "$(" in segment or "\n" in segment:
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
    elif manager == "zypper":
        if sub in {"install", "in"} and pkgs:
            new = ["pacman", "-S", *pkgs]
        elif sub in {"remove", "rm"} and pkgs:
            new = ["pacman", "-Rns", *pkgs]
        elif sub in {"search", "se"} and pkgs:
            new = ["pacman", "-Ss", *pkgs]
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
    elif manager == "xbps-install":
        install_flags = {"-S", "-u", "-y", "-f", "-R"}
        packages = [a for a in rest if not a.startswith("-")]
        if packages:
            new = ["pacman", "-S", *packages]
        elif any(a in install_flags for a in rest):
            new = ["pacman", "-Syu"]
    elif manager == "emerge":
        if sub in {"-s", "--search", "-S", "--searchdesc"} and pkgs:
            new = ["pacman", "-Ss", *pkgs]
        elif sub in {"-C", "--unmerge"} and pkgs:
            new = ["pacman", "-Rns", *pkgs]
    elif manager == "snap":
        if sub == "list":
            new = ["pacman", "-Q"]

    if new is None:
        return segment, False, manager, True

    modifying = any(flag in new for flag in ("-S", "-Rns", "-Syu"))
    if modifying and not elevated:
        new = ["sudo", *new]
    return shlex.join(new), True, None, True


def normalize_for_distro(command: str, distro: DistroInfo) -> tuple[str, str | None]:
    original = command.strip()
    if not original or not distro.is_arch:
        return original, None

    if "&&" in original and not any(ch in original for ch in "|;<>`$()\n\"'"):
        parts = [p.strip() for p in original.split("&&") if p.strip()]
        rewritten: list[str] = []
        changed = False
        for part in parts:
            new_part, part_changed, bad, _saw = _rewrite_simple(part)
            if bad:
                return "", f"Discarded an unsupported {bad} command: not valid on {distro.label}."
            changed = changed or part_changed
            rewritten.append(new_part)
        if changed:
            return " && ".join(rewritten), f"Adjusted for {distro.label}: converted package-manager commands to pacman."
        return original, None

    new, changed, bad, _saw = _rewrite_simple(original)
    if bad:
        return "", f"Discarded an unsupported {bad} command: not valid on {distro.label}."
    if changed:
        return new, f"Adjusted for {distro.label}: converted package-manager command to pacman."
    return original, None


def _with_distro_adjustment(parsed: ParsedResponse, distro: DistroInfo) -> tuple[ParsedResponse, str | None, str | None]:
    before = parsed.command
    after, note = normalize_for_distro(parsed.command, distro)
    if not note:
        return parsed, None, None
    answer = parsed.answer
    if before and before in answer and after:
        answer = answer.replace(before, after)
    if not after:
        why = ""
    else:
        why = parsed.why
    return (ParsedResponse(answer=answer, command=after, risk=parsed.risk, why=why), note, before if before != after else None)


def generate_answer(
    client: LlamaConnection,
    mode: str,
    text: str,
    distro: DistroInfo,
    *,
    failed_command: str | None = None,
    max_tokens: int = 180,
    temperature: float | None = None,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> NinoAnswer:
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
                max_tokens=max_tokens + attempt * 80,
                temperature=temperature,
                stream=stream,
                on_token=on_token,
            )
            parsed = parse_model_content(result.content)
            break
        except ModelResponseError as exc:
            last_error = exc
            messages = list(messages)
            messages.append({
                "role": "user",
                "content": "Reply with ONLY the compact JSON object with keys answer,command,risk,why.",
            })
            stream = False
            on_token = None
    if parsed is None:
        detail = str(last_error) if last_error else "unknown error"
        raise ModelResponseError(f"{detail} Try again or run `nino doctor --test`.")
    assert result is not None

    parsed, adjustment, before = _with_distro_adjustment(parsed, distro)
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
        reused_warm=getattr(client, "reused_warm", False),
    )


def answer_question(
    settings: Any,
    mode: str,
    text: str,
    distro: DistroInfo,
    *,
    failed_command: str | None = None,
    model: ModelInfo | None = None,
    stream: bool = False,
    on_token: Callable[[str], None] | None = None,
) -> NinoAnswer:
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
            stream=stream,
            on_token=on_token,
        )


def ensure_privileges(command: str, distro: DistroInfo | None = None) -> str:
    """Compatibility shim: no-op (normalization handles sudo for known rewrites)."""
    return command.strip()


def repair_incomplete_command(command: str, answer: str = "") -> str:
    """Compatibility shim: return command unchanged."""
    return command
