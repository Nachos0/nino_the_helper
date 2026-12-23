# Nino

Nino is a lightweight, local-first Linux terminal assistant. It runs a local GGUF model through `llama.cpp` (`llama-server`), gives short distro-aware answers, and **never executes a suggested command without explicit approval**.

Built for Linux terminals (first-class Arch/CachyOS support). Pure Python standard library (no Python package dependencies, no LM Studio server dependency).

## What it does

- `nino ask` — ask a Linux question and get a short answer, optionally with one suggested command.
- `nino explain` — explain what a shell command/flags do.
- `nino fix` — diagnose terminal error output and suggest the safest fix.
- `nino run` (`apply`) — preview a command, classify its risk, and run it only after explicit approval.
- `nino status` — show whether the warm local model server is running (no model load).
- `nino wake` — preload/start the warm local model server (optional, for faster next answers).
- `nino sleep` — stop the warm local model server now (free memory).
- `nino doctor` — check local model/runtime/system setup; `--test` performs a real local model request.

## Fast / warm mode (no LM Studio)

Nino can run in two local modes:

1. **On-demand (default):** starts `llama-server`, answers, then stops it.
2. **Warm mode (faster repeat questions):** `nino wake` starts a local `llama-server` in the background and Nino reuses it automatically for later `ask`/`explain`/`fix` calls.

- No duplicate model instances: Nino reuses a healthy warm server.
- `nino sleep` is an explicit memory-saving stop.
- `nino wake` sets an idle TTL (default **300s**) so the warm server auto-stops to save memory.
- Everything stays local on `127.0.0.1`.

## Safety model

- Suggested commands are previewed before execution.
- Risk is classified deterministically (`read-only`, `modifies-system`, `destructive`).
- Dangerous commands are hard-blocked (e.g. `rm -rf /`, disk wipes, fork bombs, piping downloads to a shell).
- `--json` never prompts and never executes commands.
- The local model is used for wording/diagnosis; command safety checks are enforced by Nino.

## Requirements

- Linux (x86_64 for the bundled runtime)
- Python 3.10+
- A local text GGUF model (default lookup: `~/.local/share/nino/models` or pass `--model` / `NINO_MODEL`)
  - Optional: if you already have a model in LM Studio storage, point Nino at it with `--model` / `NINO_MODEL` (Nino reads the GGUF file directly; it does **not** require the LM Studio server)
- A `llama-server` binary (bundled at `vendor/llama.cpp/llama-server`, or on `PATH`, or set via `--server` / `NINO_LLAMA_SERVER`)

## Install / run

From this project directory:

```bash
python3 bin/nino doctor
python3 bin/nino doctor --test
python3 bin/nino ask "how do I list open ports?"
```

Install as a local command (editable venv + symlink, recommended because the runtime is bundled in this repo):

```bash
python3 -m venv ~/.local/share/nino-venv
~/.local/share/nino-venv/bin/python -m pip install -e /home/nachos/nino
ln -sf ~/.local/share/nino-venv/bin/nino ~/.local/bin/nino
```

Make sure `~/.local/bin` is on your PATH (fish example):

```fish
set -Ux fish_user_paths $HOME/.local/bin $fish_user_paths
```

Then:

```bash
nino status
nino wake      # optional: preload for faster answers (TTL 300s)
nino ask "why is pacman -Sy dangerous?"
```

## CLI options

- `--model PATH` / `NINO_MODEL` — GGUF model file or directory
- `--server PATH` / `NINO_LLAMA_SERVER` — `llama-server` executable
- `--threads N` / `NINO_THREADS` — CPU threads (default: physical cores)
- `--ttl SEC` / `NINO_TTL` — warm-server idle TTL for `nino wake` (default: 300)
- `--json` — machine-readable output; never prompt/execute
- `--no-color` — disable ANSI color
- `--debug` — show runtime/timing/reference details on stderr

Environment knobs:

- `NINO_ENDPOINT` — use an existing OpenAI-compatible local endpoint instead of starting a local server
- `NINO_CTX` — context size (default: 2048)
- `NINO_MAX_TOKENS` — max response tokens (default: 180)
- `NINO_TEMPERATURE` — sampling temperature (default: 0.1)
- `NINO_TIMEOUT` — request timeout seconds (default: 180)

## How it works

1. Detects distro context (`/etc/os-release`, common tools).
2. Selects a small relevant local knowledge reference (Arch/CachyOS + common Linux).
3. Reuses a warm local `llama-server` if running; otherwise starts one locally on `127.0.0.1`.
4. Asks the model for a strict JSON response (`answer`, `command`, `risk`, `why`).
5. Validates/normalizes the command, applies deterministic risk checks, and only executes on explicit approval.

## Notes

- On Arch/CachyOS, Nino prefers `pacman` and avoids suggesting foreign package managers.
- Model/runtime are local by default; no external network is used by Nino itself.
- Default target model: Qwen 3.5 2B Q4_K_M GGUF.
- For fastest responses on small CPUs: run `nino wake` once, then ask questions while the warm server is alive.
