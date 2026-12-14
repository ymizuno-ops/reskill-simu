#!/usr/bin/env bash
# PreToolUse フック (matcher: "Agent|Task|Workflow"):
# Claude のサブエージェント・ワークフローに Fable のモデルを指定する呼び出しを止める（WS-756）。
# Fable を使うかは人が判断する（CLAUDE.md の「Fable は指定しない」）。人が使うときは、/model で自分で切り替える。
#
# 止めるもの:
#   - Agent（旧名 Task）: tool_input.model に fable を含むもの（例: "fable"・"claude-fable-5-1"。大文字小文字を問わない）。
#     プロンプトの中で Fable に触れるだけなら止めない
#   - Workflow: tool_input.script のどこかに fable を含むもの（大文字小文字を問わない）。script の中のモデルの指定は、
#     コメント・改行・変数・文字列の組み立てで書けて、確実には見分けられないため、語があれば止める。
#     モデルの指定でない言及（プロンプトの文面など）も止まるが、文面から語を外せば通る（AI が自分で直せる）
# 捕捉できないもの: /model でのメインのモデルの切り替え（人の操作）、スキルの frontmatter の model
#   （このリポジトリの他のフックと同じ「完全ではない一枚の層」）

input=$(cat)

block() {
  printf 'BLOCKED: Fable のモデルは指定できません（%s）。\n' "$1" >&2
  printf '  -> Fable を使うかは人が判断します。model を外すか、opus・sonnet を指定してください。\n' >&2
  printf '     Workflow は script に「fable」の語があるだけで止まります。モデルの指定でなければ、文面から語を外してください。\n' >&2
  exit 2
}

# python3 が動くかは、実際に動かして確かめる（Windows の python3 は Microsoft Store を開くだけの偽物のことがある）
if python3 -c "" >/dev/null 2>&1; then
  verdict=$(printf '%s' "$input" | python3 -I -c '
import json, sys
try:
    data = json.load(sys.stdin)
except Exception:
    print("unparsed")
    sys.exit(0)
if not isinstance(data, dict):
    sys.exit(0)
tool_input = data.get("tool_input")
if not isinstance(tool_input, dict):
    sys.exit(0)
model = tool_input.get("model")
if isinstance(model, str) and "fable" in model.lower():
    print("model=" + model)
elif data.get("tool_name") == "Workflow" and "fable" in json.dumps(tool_input, ensure_ascii=False).lower():
    print("Workflow の入力に fable がある")
' 2>/dev/null)
  case "$verdict" in
    "") exit 0 ;;
    unparsed) ;;  # 読めない入力は、下の簡易判定で確かめる
    *) block "$verdict" ;;
  esac
fi

# 簡易判定（python3 が無い・入力を JSON として読めないとき）。生の JSON の文字列のまま判定する
flat=$(printf '%s' "$input" | tr '\n\r\t' '   ')
# Workflow: 入力のどこかに fable（\u エスケープで書かれた文字は見分けられないので、Workflow で \u があるものも止める）
if printf '%s' "$flat" | grep -qE '"tool_name"[[:space:]]*:[[:space:]]*"Workflow"'; then
  if printf '%s' "$flat" | grep -qiE 'fable|\\u'; then
    block "簡易判定: Workflow の入力に fable がある"
  fi
  exit 0
fi
# Agent・Task: 引用符がエスケープされていない "model" の項目（プロンプトの中の文字列は \" になるので当たらない）の値を見る。
# 値にエスケープ（\）があれば、中身を確かめられないので止める
if printf '%s' "$flat" | grep -qiE '"model"[[:space:]]*:[[:space:]]*"[^"]*(fable|\\)'; then
  block "簡易判定: model に fable がある"
fi
exit 0
