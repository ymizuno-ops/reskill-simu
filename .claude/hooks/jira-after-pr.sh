#!/usr/bin/env bash
# PostToolUse フック (matcher: Bash): Jira 管理のリポジトリで gh pr create が成功したら、PR の URL を添えて課題を「レビュー中」にするよう知らせる（Claude Code 版）。
# 判定の本体は jira_issue_key.py（3テンプレートで同じ内容）。.ai/tracker.md が `tracker: jira` のときだけ働く。

# Python 3 を探す。Windows の python3 は Microsoft Store を開くだけの偽物のことがあるため、実際に動かして確かめる
for py in python3 python; do
  if "$py" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
    exec "$py" "$(dirname "$0")/jira_issue_key.py" claude after-pr
  fi
done
echo "[jira-after-pr] Python 3 が見つからないため確認を省きました（jira.md の手順で守ってください）" >&2
exit 0
