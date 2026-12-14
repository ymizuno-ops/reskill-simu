#!/usr/bin/env bash
# GitHub Actions を使わず、手元でテストを実行して、結果をコミットステータス（context: local-test）として PR に付ける。
# merge-gate.sh は PR の statusCheckRollup を読むので、Actions のチェックと同じ扱いで関門を通る。
#
#   1. 未コミットの変更があれば止まる（テストした内容と、ステータスを付けるコミットを一致させるため）
#   2. HEAD が origin に push 済みでなければ止まる（GitHub は存在しないコミットにステータスを付けられない）
#   3. .ai/ci-commands（project/.ai/ があればそちら）の各行のコマンドをすべて実行する（1つが失敗しても残りを実行する）。
#      無ければ project/tests/*.test.sh と skills/*/*.test.sh（tdd の規約）。テストが 1 つも無いときは、ステータスを付けずに終了コード 2 で止まる
#   4. 全部成功なら success、1つでも失敗なら failure を HEAD のコミットに付ける。失敗なら終了コード 1
#   5. このブランチの PR があれば、対象のコミット・コマンドごとの成功と失敗・出力の最後の行を PR にコメントする（WS-402）。
#      PR が無い、またはコメントに失敗したときは、警告だけ出して続ける（記録であって関門ではないため）
#
# local-test は、エージェントが手元で実行して自分で付けた結果（自己申告）で、独立した CI ではない。
# 偽装への対策と残るリスクは tdd の project/docs/specs/local-ci-status.md。
#
# 終了コード: 0=成功 / 1=テストの失敗・前提を満たさない / 2=テストの定義が無い
#
# 使い方: リポジトリのルート（git rev-parse --show-toplevel の出力）で bash scripts/ci-status.sh（push のあと、pr-finish の「合格の印」の前に実行する）

set -uo pipefail

CONTEXT="local-test"
REMOTE="origin"
EXIT_ERROR=1
EXIT_NO_TESTS=2

fail() {
  echo "ci-status: $1" >&2
  exit "$EXIT_ERROR"
}

# gh のラッパー（.claude/bin/gh・.codex/bin/gh）は、コミットステータスの作成を CI の偽装として止める。
# このスクリプトだけがステータスを付けてよいので、ラッパーを除いた PATH で本物の gh を呼ぶ
gh() {
  local clean
  clean="$(printf '%s' "$PATH" | tr ':' '\n' | grep -Ev '/\.(claude|codex)/bin$' | paste -sd: -)"
  PATH="$clean" command gh "$@"
}

cd "$(git rev-parse --show-toplevel)" || fail "リポジトリのルートに移れません"

[[ -z "$(git status --porcelain)" ]] || fail "未コミットの変更があります。コミットしてから実行してください"

sha="$(git rev-parse HEAD)"
git fetch --quiet "$REMOTE" 2>/dev/null || true
git branch -r --contains "$sha" 2>/dev/null | grep -q . \
  || fail "HEAD($sha) が $REMOTE に push されていません。pr-preflight.sh で push してから実行してください"

repo="$(gh repo view --json nameWithOwner -q .nameWithOwner 2>/dev/null)" || fail "リポジトリ名を取得できません（gh の認証を確かめてください）"

# テストの中で作る一時的なリポジトリのコミットに使う
export GIT_CONFIG_COUNT=3
export GIT_CONFIG_KEY_0=user.name GIT_CONFIG_VALUE_0=ci
export GIT_CONFIG_KEY_1=user.email GIT_CONFIG_VALUE_1=ci@example.com
export GIT_CONFIG_KEY_2=init.defaultBranch GIT_CONFIG_VALUE_2=main

# コマンドごとの結果（PR のコメント用）。1 件 1 行: 成功|失敗<TAB>コマンド<TAB>出力の最後の行
RESULTS=""
OUT_FILE="$(mktemp)"
BODY_FILE="$(mktemp)"
trap 'rm -f "$OUT_FILE" "$BODY_FILE"' EXIT

# run_one <表示名> <コマンド…>: 実行して出力をそのまま出し、結果を RESULTS に足す。失敗なら 1 を返す
run_one() {
  local name="$1" rc=0 last
  shift
  "$@" >"$OUT_FILE" 2>&1 </dev/null || rc=$?
  cat "$OUT_FILE"
  last="$(grep -v '^[[:space:]]*$' "$OUT_FILE" | tail -n 1 | tr '\t' ' ')"
  last="${last:0:200}"
  if [[ "$rc" -eq 0 ]]; then
    RESULTS="${RESULTS}成功	${name}	${last}
"
  else
    RESULTS="${RESULTS}失敗	${name}	${last}
"
  fi
  return "$rc"
}

run_all_tests() {
  local failed=0 ran=0 file="" f line t
  # プロジェクトのテストは .ai/ci-commands（1 行 1 コマンド。# 始まりと空行は読み飛ばす。リポジトリのルートで実行する）で定義する。
  # 無ければ tdd の規約（project/tests/*.test.sh と skills/*/*.test.sh）
  for f in project/.ai/ci-commands .ai/ci-commands; do
    if [[ -f "$f" ]]; then file="$f"; break; fi
  done
  if [[ -n "$file" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
      [[ -z "${line//[[:space:]]/}" || "$line" == \#* ]] && continue
      ran=$((ran+1))
      echo "== $line"
      if ! run_one "$line" bash -c "$line"; then
        failed=1
        echo "ci-status: 失敗しました: $line" >&2
      fi
    done < "$file"
  else
    for t in project/tests/*.test.sh skills/*/*.test.sh; do
      [[ -f "$t" ]] || continue
      ran=$((ran+1))
      echo "== $t"
      if ! run_one "$t" bash "$t"; then
        failed=1
        echo "ci-status: $t が失敗しました" >&2
      fi
    done
  fi
  # テストが 1 つも無いまま success にしない（定義の消し忘れ・書き間違いで素通りさせないため）。
  # 「テストの定義が無い」は専用の終了コードで知らせる（pr-finish はこのとき止まらず、CI が無いリポジトリとして承認レーンへ進める）
  if [[ "$ran" -eq 0 ]]; then
    echo "ci-status: 実行するテストがありません。.ai/ci-commands にテストのコマンドを 1 行 1 コマンドで書いてください" >&2
    exit "$EXIT_NO_TESTS"
  fi
  return "$failed"
}

run_all_tests
result=$?

if [[ "$result" -eq 0 ]]; then
  state="success"; description="手元のテストがすべて成功しました"
else
  state="failure"; description="手元のテストに失敗があります"
fi

gh api "repos/$repo/statuses/$sha" -f state="$state" -f context="$CONTEXT" -f description="$description" >/dev/null \
  || fail "ステータス($state)を付けられませんでした"

echo "ci-status: $sha に $CONTEXT=$state を付けました"

# 実行したコマンドと結果を PR に残す（人が後から、何を実行して何が出たかを確かめられるように）
pr="$(gh pr view --json number -q .number 2>/dev/null)" || pr=""
if [[ -n "$pr" ]]; then
  {
    echo "### local-test: ${state}（scripts/ci-status.sh）"
    echo
    echo "- 対象のコミット: $sha"
    echo "- これはエージェントが手元で実行して付けた結果で、独立した CI ではありません"
    echo
    echo "| 結果 | コマンド | 出力の最後の行 |"
    echo "|---|---|---|"
    while IFS=$'\t' read -r mark name last; do
      [[ -n "$mark" ]] || continue
      echo "| $mark | \`${name//|/\\|}\` | ${last//|/\\|} |"
    done <<<"$RESULTS"
  } > "$BODY_FILE"
  gh pr comment "$pr" --body-file "$BODY_FILE" >/dev/null \
    && echo "ci-status: 実行したコマンドと結果を PR #$pr にコメントしました" \
    || echo "ci-status: PR #$pr へのコメントに失敗しました（ステータスは付いています）" >&2
else
  echo "ci-status: このブランチの PR が無いので、結果のコメントは書きません"
fi
[[ "$result" -eq 0 ]]
