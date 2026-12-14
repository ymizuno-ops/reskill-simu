#!/usr/bin/env bash
# PostToolUse フック (matcher: Edit|Write): 編集したファイル1つを、プロジェクトの設定から見つけたフォーマッタで整形する。
# 整形の指摘にレビューの回数を使わないための hook。lint は行わない（lint の失敗は CI とレビューが見る）。
#
# フォーマッタの見つけ方: 編集したファイルのフォルダから上へたどり、最初に設定が見つかったフォルダのものを使う
#   Prettier : .prettierrc* があるか、package.json に "prettier" がある。対象は js/jsx/ts/tsx/json/css/scss/md/yaml/yml/html/vue
#   Ruff     : ruff.toml / .ruff.toml があるか、pyproject.toml に [tool.ruff がある。対象は py
#   Black    : pyproject.toml に [tool.black] がある（Ruff が無いときだけ）。対象は py
#   gofmt    : go.mod がある。対象は go
#   rustfmt  : Cargo.toml がある。対象は rs
# 実行ファイルは、そのフォルダの node_modules/.bin / .venv/bin を先に見て、無ければ PATH から探す。
#
# 何もしないとき: 設定が無い・実行ファイルが無い・対象外の拡張子・入力が読めない・ファイルが無い。
# 整形に失敗しても編集を止めない（常に終了コード 0。失敗は標準エラーに1行）。
# 上へたどる上限は CLAUDE_PROJECT_DIR（無ければ入力の cwd）。どちらも無いとき、またはファイルがその外にあるときは何もしない。

input=$(cat)

command -v python3 >/dev/null 2>&1 || exit 0

# 入力 JSON から file_path と cwd を取り出す（読めなければ何もしない）
parsed=$(printf '%s' "$input" | python3 -c 'import sys, json
d = json.load(sys.stdin)
print(d.get("tool_input", {}).get("file_path", ""))
print(d.get("cwd", ""))' 2>/dev/null) || exit 0
path=$(printf '%s\n' "$parsed" | sed -n 1p)
cwd=$(printf '%s\n' "$parsed" | sed -n 2p)
[ -n "$path" ] && [ -f "$path" ] || exit 0

ext="${path##*.}"
[ "$ext" != "$path" ] || exit 0  # 拡張子なし

# 上へたどる上限はプロジェクトの根。決まらなければ何もしない（ファイルシステムの根まで上らない）
top="${CLAUDE_PROJECT_DIR:-$cwd}"
[ -n "$top" ] || exit 0
top="$(cd "$top" 2>/dev/null && pwd -P)" || exit 0

# プロジェクトの外のファイルは整形しない（外のフォルダの設定・実行ファイルを拾わないため）
file_dir="$(cd "$(dirname "$path")" 2>/dev/null && pwd -P)" || exit 0
case "$file_dir/" in "$top"/*) ;; *) exit 0 ;; esac

# 設定ファイルを上へたどって探し、「種類<TAB>フォルダ」を出す（無ければ何も出さない）
find_formatter() {
  local dir="$file_dir"
  while :; do
    case "$ext" in
      js|jsx|ts|tsx|json|css|scss|md|yaml|yml|html|vue)
        if ls "$dir"/.prettierrc* >/dev/null 2>&1 \
           || { [ -f "$dir/package.json" ] && grep -q '"prettier"' "$dir/package.json"; }; then
          printf 'prettier\t%s\n' "$dir"; return
        fi ;;
      py)
        if [ -f "$dir/ruff.toml" ] || [ -f "$dir/.ruff.toml" ] \
           || { [ -f "$dir/pyproject.toml" ] && grep -q '^\[tool\.ruff' "$dir/pyproject.toml"; }; then
          printf 'ruff\t%s\n' "$dir"; return
        fi
        if [ -f "$dir/pyproject.toml" ] && grep -q '^\[tool\.black\]' "$dir/pyproject.toml"; then
          printf 'black\t%s\n' "$dir"; return
        fi ;;
      go)
        if [ -f "$dir/go.mod" ]; then printf 'gofmt\t%s\n' "$dir"; return; fi ;;
      rs)
        if [ -f "$dir/Cargo.toml" ]; then printf 'rustfmt\t%s\n' "$dir"; return; fi ;;
      *) return ;;
    esac
    [ "$dir" != "$top" ] && [ "$dir" != "/" ] || return
    dir="$(dirname "$dir")"
  done
}

found="$(find_formatter)"
[ -n "$found" ] || exit 0
kind="${found%%	*}"
dir="${found#*	}"

# 実行ファイルを決める（フォルダの中 → PATH。無ければ何もしない）
exe=""
case "$kind" in
  prettier) [ -x "$dir/node_modules/.bin/prettier" ] && exe="$dir/node_modules/.bin/prettier" ;;
  ruff|black) [ -x "$dir/.venv/bin/$kind" ] && exe="$dir/.venv/bin/$kind" ;;
esac
[ -n "$exe" ] || exe="$(command -v "$kind" 2>/dev/null || true)"
[ -n "$exe" ] || exit 0

# 設定のあるフォルダで実行する（Prettier・Ruff はそこで設定を読むため）
case "$kind" in
  prettier) (cd "$dir" && "$exe" --log-level warn --write "$path") >/dev/null 2>&1 ;;
  ruff)     (cd "$dir" && "$exe" format --quiet "$path") >/dev/null 2>&1 ;;
  black)    (cd "$dir" && "$exe" --quiet "$path") >/dev/null 2>&1 ;;
  gofmt)    "$exe" -w "$path" >/dev/null 2>&1 ;;
  rustfmt)  "$exe" --quiet "$path" >/dev/null 2>&1 ;;
esac || echo "format-on-edit: $kind で $path を整形できませんでした（編集は止めません）。" >&2

exit 0
