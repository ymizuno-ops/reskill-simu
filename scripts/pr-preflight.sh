#!/usr/bin/env bash
# PR を作る前に実行する: 既定ブランチ（main 等）の最新を取り込んでいるかを確かめ、取り込み済みなら push する。
# PR の作成（gh pr create）はこのあと別に行う（Jira のフックが gh pr create を見ているため、ここでは作らない）。
#
#   1. core.hooksPath が未設定なら .githooks に設定する（pre-push フックを有効にする）。
#      .git/hooks に既存の hook があれば、動かなくなるため設定せずに警告する
#   2. 最新を取り込んでいれば push して終わる（終了コード 0）
#   3. 遅れていれば rebase して止まる（終了コード 3）。テストを実行してから、もう一度実行する
#   4. rebase がコンフリクトしたら中止して止まる（終了コード 4）。rebase をやり直して解消してから、もう一度実行する（AI は両立できる範囲で自動で解消する）
#   5. push の前に .ai/log.md の見出しの前の空行と、.ai/ERRORS.md の記録の形（見出しの前の空行・「取り込み」の行）を整え、直したらコミットを1つ足す
#      （merge=union の結合で、見出しの前の空行が消えるため）
#
# 使い方: リポジトリのルート（git rev-parse --show-toplevel の出力）で bash scripts/pr-preflight.sh（サブフォルダのプロジェクトからでも動く）

set -euo pipefail

HOOKS_DIR=".githooks"
REMOTE="origin"
EXIT_ERROR=1
EXIT_REBASED=3
EXIT_CONFLICT=4

fail() {
  echo "pr-preflight: $1" >&2
  exit "${2:-$EXIT_ERROR}"
}

# リモートの既定ブランチ名を返す（origin/HEAD → main → master の順。分からなければ空）
default_branch() {
  local head name
  head=$(git symbolic-ref --quiet --short "refs/remotes/$REMOTE/HEAD" 2>/dev/null) && { echo "${head#"$REMOTE"/}"; return; }
  for name in main master; do
    git rev-parse --verify --quiet "refs/remotes/$REMOTE/$name" >/dev/null && { echo "$name"; return; }
  done
  return 0
}

cd "$(git rev-parse --show-toplevel)"

hooks_path=$(git config --get core.hooksPath || true)
if [ -z "$hooks_path" ]; then
  # .git/hooks に既存の hook があれば設定しない（core.hooksPath を設定すると .git/hooks は読まれなくなるため）
  existing_hooks=$(find "$(git rev-parse --git-common-dir)/hooks" -maxdepth 1 -type f ! -name '*.sample' -exec basename {} \; 2>/dev/null | sort | tr '\n' ' ')
  if [ -n "$existing_hooks" ]; then
    echo "pr-preflight: .git/hooks に既存の hook（${existing_hooks% }）があるため、core.hooksPath は設定しません（設定すると既存の hook が動かなくなります）。" >&2
    echo "  -> 既存の pre-push から $HOOKS_DIR/pre-push を呼ぶか、既存の hook を $HOOKS_DIR に移してから git config core.hooksPath $HOOKS_DIR を実行してください。" >&2
  else
    git config core.hooksPath "$HOOKS_DIR"
    echo "pr-preflight: core.hooksPath を $HOOKS_DIR に設定しました（pre-push フックが有効になります）。"
  fi
elif [ "$hooks_path" != "$HOOKS_DIR" ]; then
  echo "pr-preflight: core.hooksPath が $hooks_path に設定されているため変えません。$HOOKS_DIR/pre-push はそちらから呼んでください。" >&2
fi

git remote get-url "$REMOTE" >/dev/null 2>&1 || fail "リモート $REMOTE がありません。"

branch=$(git branch --show-current)
[ -n "$branch" ] || fail "ブランチにいません（detached HEAD）。"
[ -z "$(git status --porcelain)" ] || fail "未コミットの変更があります。コミットしてから実行してください。"

git fetch --quiet "$REMOTE" || fail "$REMOTE から取得できませんでした。"
default=$(default_branch)
[ -n "$default" ] || fail "$REMOTE の既定ブランチが分かりません。"
[ "$branch" != "$default" ] || fail "既定ブランチ（${default}）にいます。ブランチを切ってから実行してください。"

if ! git merge-base --is-ancestor "$REMOTE/$default" HEAD; then
  if ! git rebase "$REMOTE/$default"; then
    git rebase --abort
    fail "$REMOTE/$default とコンフリクトしたため rebase を中止しました。git rebase $REMOTE/$default で解消してから、もう一度実行してください。" "$EXIT_CONFLICT"
  fi
  fail "$REMOTE/$default の最新を取り込みました（rebase）。テストを実行して確かめてから、もう一度実行してください。" "$EXIT_REBASED"
fi

# 整える対象のファイル（通常のファイルとして git 管理しているものだけ）を「パス」で1行1件出す
# シンボリックリンクを辿って書き戻すと、リンク先（リポジトリの外のファイル）の中身をコミット・push してしまうため、通常のファイルだけを扱う
tracked_regular_files() {
  local mode file
  while IFS=" " read -r mode file; do
    [ -n "$file" ] || continue
    case "$mode" in 100644|100755) ;; *) continue ;; esac
    [ -f "$file" ] && [ ! -L "$file" ] || continue
    printf '%s\n' "$file"
  done <<EOF2
$(git ls-files -s -- "$@" | awk -F '\t' '{ split($1, meta, " "); print meta[1] " " $2 }')
EOF2
}

# awk のプログラム（$1）でファイルを書き換え、変わったら 0 を返す
# 改行（CR）の違いだけは「変わった」としない。作業ツリーが CRLF（Windows の core.autocrlf=true）だと、
# Windows の awk が一部の CR を落とすが、git から見ると変更が無く、コミットが「変更なし」で失敗するため
# 一時ファイルは mktemp で新しく作る（決まった名前だと、同じ名前のシンボリックリンクがリポジトリにあるとき、
# リンク先＝リポジトリの外のファイルに書いてしまうため）。書き戻しは mv ではなく中身のコピーにして、
# 元のファイルの権限を変えない（対象は tracked_regular_files で通常のファイルと確かめ済み）
rewrite_with() {
  local prog="$1" file="$2" tmp
  tmp=$(mktemp "$(dirname "$file")/.preflight.XXXXXX") || return 1
  awk "$prog" "$file" > "$tmp"
  # 末尾の改行だけの差は「変更なし」とする。awk の print は全行に改行を付けるため、最後の行に改行の無いファイルは、
  # 整える跡が無くても cmp が差ありと判定し、merge=union の跡の修復ではないコミットを作っていた。$(...) は末尾の改行を落とす（WS-509）
  if [ "$(tr -d '\r' < "$file")" = "$(tr -d '\r' < "$tmp")" ]; then
    rm -f "$tmp"
    return 1
  fi
  cat "$tmp" > "$file"
  rm -f "$tmp"
  return 0
}

# .ai/log.md: 日付の見出しの前に空行が無ければ入れる（merge=union の結合で消えるため）
LOG_PROG='{ line = $0; sub(/\r$/, "", line) }
  NR > 1 && line ~ /^## [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]/ && prev != "" { print "" }
  { print; prev = line }'

# .ai/ERRORS.md: 並行したブランチが同じ位置に記録を足すと、merge=union が両側の同じ行（記録の末尾の「**取り込み**: 未」と
# 空行）を1つにまとめて消す。その跡は「記録の最後の行のすぐ次に、空行をはさまず次の日付の見出しが来る」形になるので、
# その形のときだけ、空行と（無ければ）「**取り込み**: 未」を足し戻す。消えるのは両側に同じ行がある場合だけで、新しい記録の値は「未」。
# 空行で区切られた記録（「取り込み」の行がもともと無い古い記録など）と、HTML のコメント（記入例）の中は触らない
ERRORS_PROG='function flush(joined,   i, last) {
    if (n == 0) return
    if (joined && rec && !has) {
      last = n
      while (last > 0 && sb[last] == "") last--
      for (i = n; i > last; i--) { b[i + 1] = b[i]; sb[i + 1] = sb[i] }
      b[last + 1] = "**取り込み**: 未"; sb[last + 1] = b[last + 1]; n++
    }
    for (i = 1; i <= n; i++) print b[i]
    prev = sb[n]; n = 0
  }
  { line = $0; sub(/\r$/, "", line) }
  incomment { b[++n] = $0; sb[n] = line; if (line ~ /-->/) incomment = 0; next }
  line ~ /<!--/ && line !~ /-->/ { incomment = 1; b[++n] = $0; sb[n] = line; next }
  line ~ /^## [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]/ {
    before = (n > 0) ? sb[n] : prev
    joined = (NR > 1 && before != "")
    flush(joined)
    if (joined) print ""
    rec = 1; has = 0; b[++n] = $0; sb[n] = line; next
  }
  {
    b[++n] = $0; sb[n] = line
    if (line ~ /^\*\*取り込み\*\*:/) has = 1
  }
  END { flush(0) }'

# log.md と ERRORS.md（サブフォルダのものも含む）を整え、直したファイルがあればコミットする
fix_log_blank_lines() {
  local file fixed=""
  while IFS= read -r file; do
    [ -n "$file" ] || continue
    if rewrite_with "$LOG_PROG" "$file"; then fixed="$fixed $file"; fi
  done <<EOF3
$(tracked_regular_files '.ai/log.md' '*/.ai/log.md')
EOF3
  while IFS= read -r file; do
    [ -n "$file" ] || continue
    if rewrite_with "$ERRORS_PROG" "$file"; then
      fixed="$fixed $file"
      echo "pr-preflight: ${file} の記録の形（見出しの前の空行・「取り込み」の行）を整えました。足し戻した「取り込み」の行は「未」です。"
    fi
  done <<EOF4
$(tracked_regular_files '.ai/ERRORS.md' '*/.ai/ERRORS.md')
EOF4
  if [ -n "$fixed" ]; then
    # shellcheck disable=SC2086  # パスに空白は含まれない前提で、1件ずつ渡す
    git add -- $fixed
    git commit --quiet -m "chore: .ai/log.md・.ai/ERRORS.md の形を整える（merge=union の結合で消えた空行・行を戻す）"
    echo "pr-preflight: .ai/log.md・.ai/ERRORS.md の形を整えてコミットしました（${fixed# }）。"
  fi
}

fix_log_blank_lines

# rebase で書き換えた履歴も push できるよう --force-with-lease を付ける（他人の push は上書きしない）
git push --force-with-lease -u "$REMOTE" "$branch"
echo "pr-preflight: $REMOTE/$default の最新を取り込み済みです。gh pr create で PR を作れます。"
