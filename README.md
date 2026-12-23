# Nino

Nino is a lightweight, local-first Linux terminal assistant. It runs a local GGUF model through `llama.cpp` (`llama-server`) on demand, gives short distro-aware answers, and **never executes a suggested command without explicit approval**.

Built for Linux terminals with first-class Arch Linux / CachyOS support. Pure Python standard library: no pip install, no daemon, no telemetry, no cloud APIs.

## What it does

- `nino ask` — ask a Linux question and get a short answer plus at most one suggested command.
- `nino explain` — explain what a shell command and its flags do.
- `nino fix` — diagnose terminal error output (pipe or arguments) and suggest the safest fix.
- `nino run` (alias `apply`) — preview a command, classify its risk, and run it only after explicit approval.
- `nino doctor` — check model/runtime/distro setup; `--test` performs a real local model request.

The default model is Qwen3.5-2B `Q4_K_M` from LM Studio, and the default runtime is the bundled official `llama.cpp` build in `vendor/llama.cpp/`.

## Requirements

- Linux (x86_64 for the bundled runtime)
- Python 3.10+ (standard library only)
- A local text GGUF model, by default at:
  `~/.lmstudio/models/lmstudio-community/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf`
- A `llama-server` binary: bundled at `vendor/llama.cpp/llama-server`, on `PATH`, or set via `--server` / `NINO_LLAMA_SERVER`

`mmproj-*.gguf` multimodal projector files and `.part` downloads in the model directory are ignored.

## Install

From the project directory:

```bash
./install.sh
```

This links `~/.local/bin/nino -> <project>/bin/nino` and appends a marked `PATH` block for `~/.local/bin` to `~/.config/fish/config.fish`, `~/.bashrc`, and `~/.zshrc` if missing. Open a new terminal (or run `fish_add_path ~/.local/bin` / `source ~/.bashrc`) and check:

```bash
nino doctor
nino doctor --test
```

Manual install alternative:

```bash
mkdir -p ~/.local/bin
ln -s "$PWD/bin/nino" ~/.local/bin/nino
```

No sudo is required to install or run Nino.

## Quick start

From the project directory (or use `nino` once installed):

```bash
python3 bin/nino doctor
python3 bin/nino doctor --test

python3 bin/nino ask "why is pacman -Sy dangerous?"
python3 bin/nino explain "ss -tulpn | grep 8080"
printf 'error: failed to synchronize all databases (unable to lock database)\n' \
  | python3 bin/nino fix --command "sudo pacman -Syu"

# Preview + explicit approval before running:
python3 bin/nino run "pacman -Qs openssh"
```

Also runnable as a module:

```bash
python3 -m nino doctor
```

## Approvals and exit codes

- Suggested commands are always previewed first with a deterministic risk label:
  `read-only`, `modifies-system`, or `destructive`.
- Read-only commands ask `[y/N]`; modifying and destructive commands require typing `yes`.
- Catastrophic commands are hard-blocked and return exit code `2` without prompting (e.g. recursive delete of system paths, disk formats/wipes, fork bombs, piping a download into a shell).
- Approval is read from `/dev/tty`, so `error | nino fix` can still ask. If stdout is not a terminal or `--json` is used, Nino never prompts and never executes; it prints `Run it with: nino run '...'` instead.
- Exit codes: `0` success / no command / declined suggestion, `1` error / `nino run` declined or non-interactive, `2` blocked command or usage error, `130` interrupted. An approved command's exit status is returned unchanged (`nino run`).

## CLI options

```text
nino [--model PATH] [--server PATH] [--threads N] [--json] [--no-color] [--debug] COMMAND ...

Commands:
  ask      ask a Linux question (argument or stdin)
  explain  explain a shell command
  fix      diagnose terminal error output; --command CMD names the failed command
  run      preview and execute a command after approval (alias: apply)
  doctor   check local setup; --test runs a real model request
```

- `--model PATH` / `NINO_MODEL` — GGUF model file or directory containing one
- `--server PATH` / `NINO_LLAMA_SERVER` — `llama-server` executable
- `--threads N` / `NINO_THREADS` — CPU threads (default: physical cores, no SMT oversubscription)
- `--json` — machine-readable JSON on stdout; never prompts or executes
- `--no-color` — disable ANSI color (also honors `NO_COLOR`)
- `--debug` — runtime/timing/reference details on stderr (and a traceback for unexpected errors)

Environment knobs:

- `NINO_ENDPOINT` — use an existing OpenAI-compatible `llama-server` endpoint (e.g. `http://127.0.0.1:8080`) instead of starting one; no local server is managed
- `NINO_CTX` — context size (default: `4096`)
- `NINO_MAX_TOKENS` — max response tokens (default: `260`)
- `NINO_TEMPERATURE` — sampling temperature (default: `0.15`)
- `NINO_TIMEOUT` — request timeout seconds (default: `240`)
- `NINO_DEBUG=1` — same as `--debug`

### JSON output

`nino --json ask|explain|fix|doctor` prints a single JSON object on stdout (errors print `{"ok": false, "error": "..."}` and exit `1`). Question/answer results include:

```json
{
  "mode": "ask",
  "answer": "...",
  "command": "sudo pacman -S htop",
  "risk": "modifies-system",
  "why": "...",
  "blocked": null,
  "adjusted": "Added sudo for a command that needs root.",
  "version": "0.1.0",
  "distro": {"id": "cachyos", "family": "arch", "package_manager": "pacman"},
  "references": ["pacman-basics"],
  "elapsed_s": 16.4
}
```

## How it works

1. Detects the distro from `/etc/os-release` and common tools (`chwd`, `pkgfile`, `paccache`, AUR helpers, etc.).
2. Selects a small, curated local reference for Arch/CachyOS or general Linux (`nino/knowledge.py`).
3. Starts `llama-server` locally on `127.0.0.1` on a random port for the request, with thinking disabled and a strict JSON schema; it is terminated in a `finally` block (startup ≈1.5–4s on this CPU).
4. Validates the model's JSON response and applies deterministic corrections on Arch/CachyOS:
   - converts or discards foreign package-manager commands (never offers `apt`/`dnf`/`rpm`/`snap` on Arch/CachyOS),
   - adds `sudo` to modifying Arch admin commands when missing,
   - repairs incomplete `chwd -i` to `chwd -a`,
   - replaces direct `rm /var/lib/pacman/db.lck` fixes with the read-only `pgrep -a pacman` check first,
   - drops remote-host `systemctl ... sshd` actions from local fixes and drops echoed commands in `explain` mode,
   - supplies the verified package command for common missing shared libraries if the model only described it in prose.
5. Classifies risk independently of the model, computes hard blocks, and only executes after explicit approval.

## Refreshing the bundled runtime

The official `llama.cpp` Linux x86_64 runtime subset lives in `vendor/llama.cpp/` (`llama-server`, shared libraries, `LICENSE`, `VERSION`).

```bash
python3 scripts/fetch_runtime.py          # verify existing install, or download and extract
python3 scripts/fetch_runtime.py --force  # re-download official b13660 and replace
python3 scripts/fetch_runtime.py --archive llama.tar.gz --force
```

The script pulls the official `b13660` release asset, extracts only `llama-server`, `lib*.so*`, and the license, and verifies `llama-server --version`.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

- Unit and CLI tests cover model discovery/GGUF parsing, distro detection, safety classification/hard blocks/execution, knowledge retrieval, response parsing/rewrites/guards, UI rendering and approval matching, doctor reporting, and every CLI flow (argument/stdin input, JSON, `--debug`, `run`/`apply`, blocked/declined/approved commands via a real pty and a fake local OpenAI-compatible endpoint).
- Live integration tests (`tests/test_integration.py`) drive the real local Qwen3.5-2B model through `ask`, `explain`, `fix`, and `doctor --test`, and assert no `llama-server` process is left running. They are skipped automatically when the default model or bundled runtime is missing.
- The test suite uses no network and no third-party packages.

## Project layout

```text
bin/nino                 executable launcher (symlinked by install.sh)
nino/cli.py              argparse CLI and command flows
nino/config.py           environment/CLI settings
nino/distro.py           /etc/os-release and tool detection
nino/model.py            GGUF discovery and metadata reader
nino/knowledge.py        curated Arch/CachyOS + general Linux references
nino/engine.py           prompt, JSON validation, distro/safety corrections
nino/runtime.py          on-demand llama-server manager + local HTTP client
nino/safety.py           deterministic blocklist, risk levels, execution
nino/ui.py               plain/ANSI rendering, /dev/tty approvals, JSON
nino/diagnostics.py      `nino doctor` checks and report
nino/hardware.py         CPU/memory helpers
vendor/llama.cpp/        bundled official llama.cpp runtime subset
scripts/fetch_runtime.py download/extract/verify the runtime
tests/                   stdlib unittest suite + fake HTTP endpoint + pty helpers
install.sh               ~/.local/bin symlink + shell PATH setup
```

## Notes

- On Arch/CachyOS, Nino prefers `pacman` and avoids foreign package managers; `paru`/`yay` are only mentioned when detected as installed.
- A 2B model is small: Nino keeps a compact curated reference in the prompt and applies deterministic safety corrections, which is why accuracy is much higher than raw model output. It remains a local model — review the preview before approving any command.
- No external network is used by the assistant itself. Only `scripts/fetch_runtime.py` downloads from GitHub, and only when you run it.
