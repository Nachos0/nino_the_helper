#!/usr/bin/env bash
# Install Nino's launcher without sudo and add ~/.local/bin to user shells.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="$HOME/.local/bin"
LINK="$BIN_DIR/nino"
START_MARK="# >>> nino local bin >>>"
END_MARK="# <<< nino local bin <<<"

mkdir -p "$BIN_DIR"
ln -sfn "$ROOT/bin/nino" "$LINK"
printf 'Linked %s -> %s\n' "$LINK" "$ROOT/bin/nino"

add_block() {
  local file="$1"
  local block="$2"
  mkdir -p "$(dirname -- "$file")"
  touch "$file"
  if grep -Fq "$START_MARK" "$file"; then
    printf 'PATH block already present in %s\n' "$file"
    return 0
  fi
  if [ -s "$file" ]; then
    printf '\n' >> "$file"
  fi
  printf '%s\n' "$block" >> "$file"
  printf 'Added ~/.local/bin to PATH in %s\n' "$file"
}

POSIX_BLOCK="$START_MARK
case \":\$PATH:\" in
  *\":\$HOME/.local/bin:\"*) ;;
  *) export PATH=\"\$HOME/.local/bin:\$PATH\" ;;
esac
$END_MARK"

FISH_BLOCK="$START_MARK
if test -d \"\$HOME/.local/bin\"
    if not contains -- \"\$HOME/.local/bin\" \$PATH
        set -gx PATH \"\$HOME/.local/bin\" \$PATH
    end
end
$END_MARK"

add_block "$HOME/.config/fish/config.fish" "$FISH_BLOCK"
add_block "$HOME/.bashrc" "$POSIX_BLOCK"
add_block "$HOME/.zshrc" "$POSIX_BLOCK"

printf '\nInstalled: '
"$LINK" --version
printf '\nNino is ready. Open a new terminal, or run:\n'
case "${SHELL:-}" in
  */fish) printf '  fish_add_path "$HOME/.local/bin" && nino doctor --test\n' ;;
  */zsh) printf '  source ~/.zshrc && nino doctor --test\n' ;;
  *) printf '  source ~/.bashrc && nino doctor --test\n' ;;
esac
