#!/usr/bin/env bash
# SessionStart フック: AI の Bash コマンドの PATH の先頭に、gh のラッパー（.claude/bin/gh）を足す。
# Claude Code が渡す CLAUDE_ENV_FILE に export を書くと、以降の Bash コマンドに環境変数が引き継がれる。
# 人が端末で打つ gh には影響しない。ラッパーの働きは .claude/bin/gh の先頭を参照。
set -eu

[ -n "${CLAUDE_ENV_FILE:-}" ] || exit 0

bin_dir="${CLAUDE_PROJECT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}/.claude/bin"
# Windows（Git Bash）では CLAUDE_PROJECT_DIR が C:\... や C:/... の形で渡されうる。PATH は : で区切るため、/c/... の形に直す
case "$bin_dir" in
  [A-Za-z]:*) command -v cygpath >/dev/null 2>&1 && bin_dir="$(cygpath -u "$bin_dir")" ;;
esac
[ -x "$bin_dir/gh" ] || exit 0

# 空白を含むパスでも壊れないように、シェルの引用符で囲んで書く
printf 'export PATH=%q:"$PATH"\n' "$bin_dir" >> "$CLAUDE_ENV_FILE"
