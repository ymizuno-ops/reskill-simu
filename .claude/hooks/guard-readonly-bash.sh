#!/usr/bin/env bash
# sub-review.md の agent-scoped PreToolUse フック (matcher: "Bash"):
# レビュー担当の sub-review を「編集できないレビュアー」にする（WS-397）。
#
# サブエージェントの tools: では Bash を「全部」か「無し」にしかできない（Bash(git diff *) のような指定は
# Bash 全体を外す。https://code.claude.com/docs/en/sub-agents）。review-local は git diff などで差分を読むので
# Bash は要る。そこで、このフックで「読むだけのコマンド」だけを通し、ほかは止める。
#
# 許す形を先に決め、それ以外は止める（拒否する形を数え上げない。ERRORS.md の 2026-10-29）:
#   - 区切りは | && || だけ。; & > < $ ` 改行・環境変数の前置き・パス付きのプログラムは止める
#   - 各コマンドは下の許可リストの名前だけ。書き込みや外部プログラムの実行につながるオプションは止める
#   - git は作業中のリポジトリだけを読む（-C・--git-dir などで別のリポジトリを指さない）
#   - 解析できない・python3 が動かないときも止める（sub-review.md で onFailure: block も付けている）

input=$(cat)

if ! python3 -c "" >/dev/null 2>&1; then
  echo "[guard-readonly-bash] python3 が動かないため、読み取りのコマンドかどうか確かめられません。sub-review では Bash を止めます。" >&2
  exit 2
fi

reason=$(printf '%s' "$input" | python3 -I -c '
import json, shlex, sys

GIT_READ = {"diff", "log", "show", "rev-parse", "merge-base", "status", "ls-files", "ls-tree",
            "cat-file", "blame", "grep", "shortlog", "describe", "name-rev", "rev-list"}
# オプションを気にせず通せるもの（ファイルへの書き込みや外部プログラムの実行のオプションを持たない）。
# sort（--compress-program・-o）・rg（--pre・--hostname-bin）・file（-C）は、そうしたオプションを持つので入れない
SIMPLE = {"cat", "head", "tail", "wc", "ls", "grep", "cut", "tr", "diff",
          "stat", "pwd", "echo", "find", "basename", "dirname", "realpath", "nl", "true", "test", "cloc"}
# オプションを許可リストで絞るもの（ここに無い - で始まる引数は止める）
ALLOWED_OPTS = {
    "cloc": ("--quiet", "--json", "--by-file", "--md", "--csv", "--hide-rate",
             "--exclude-dir=", "--include-lang=", "--exclude-lang=", "--include-ext=", "--exclude-ext="),
}
# コマンドごとに止めるオプション（書き込み・外部プログラムの実行）。git は長いオプションの省略形（--outp= など）も止める
BAD_OPTS = {
    "git": ("--output", "--ext-diff", "-O", "--open-files-in-pager", "--exec", "-c", "--config-env"),
    "find": ("-exec", "-execdir", "-delete", "-ok", "-okdir", "-fprint", "-fprint0", "-fprintf", "-fls"),
}

def deny(msg):
    print(msg)
    sys.exit(0)

try:
    cmd = json.load(sys.stdin).get("tool_input", {}).get("command", "")
except Exception:
    deny("入力の JSON を読めません")
if not isinstance(cmd, str) or not cmd.strip():
    deny("コマンドが空です")
for ch, name in (("\n", "改行"), ("$", "$"), ("`", "バッククォート"), (">", "リダイレクト >"), ("<", "リダイレクト <")):
    if ch in cmd:
        deny(f"{name} を含むコマンドは通しません")

# 引用符の外のグロブ・ブレース（* ? [ {）は止める。bash が展開すると、リポジトリのファイル名
# （例 --output=x という名前のファイル）がオプションとして渡り、判定した字面と実際の引数が食い違うため
quote = None
i = 0
while i < len(cmd):
    c = cmd[i]
    if quote == "\047":
        if c == "\047":
            quote = None
    elif c == "\\" and quote != "\047":
        i += 1                                            # 次の 1 文字はそのままの文字
    elif quote == "\"":
        if c == "\"":
            quote = None
    elif c in ("\047", "\""):
        quote = c
    elif c in "*?[{":
        deny(f"引用符の外の {c}（グロブ・ブレースの展開）は通しません。引用符で囲んでください")
    i += 1

try:
    lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = ""                                   # bash は語の途中の # をコメントにしないので、shlex でも切らない
    tokens = list(lex)
except ValueError as e:
    deny(f"コマンドを解析できません（{e}）")

segments, cur = [], []
for t in tokens:
    if t and all(c in "|&;()" for c in t):
        if t not in ("|", "&&", "||"):
            deny(f"区切り {t} は通しません（| && || だけ）")
        if not cur:
            deny("空のコマンドがあります")
        segments.append(cur); cur = []
    else:
        cur.append(t)
if not cur:
    deny("空のコマンドがあります")
segments.append(cur)

for seg in segments:
    prog, args = seg[0], seg[1:]
    if "=" in prog:
        deny(f"環境変数の前置き（{prog}）は通しません")
    if "/" in prog:
        deny(f"パス付きのプログラム（{prog}）は通しません")
    if prog in ALLOWED_OPTS:
        for a in args:
            if a.startswith("-") and not any(a == o or (o.endswith("=") and a.startswith(o)) for o in ALLOWED_OPTS[prog]):
                deny(f"{prog} の {a} は許可したオプションではありません")
    for opt in BAD_OPTS.get(prog, ()):
        for a in args:
            name = a.split("=", 1)[0]
            if prog == "git" and opt.startswith("--") and name.startswith("--") and len(name) > 2 and opt.startswith(name):
                hit = True                                       # git は一意な省略形を受け付ける（--outp= → --output=）
            elif opt.startswith("--") or len(opt) > 2:
                hit = a == opt or a.startswith(opt)              # --output=… や -execdir も含める
            else:
                # 1 文字の短いオプションは、まとめた書き方（-uo・-nO）も含める
                hit = a.startswith("-") and not a.startswith("--") and opt[1] in a[1:]
            if hit:
                deny(f"{prog} の {a} は通しません（書き込みや外部プログラムの実行につながるため）")
    if prog == "git":
        # 全体のオプション（-C・--git-dir・--work-tree など）は通さない。別のリポジトリを指すと、
        # その設定（core.fsmonitor など）から外部のコマンドが動きうるため。作業中のリポジトリだけを読む
        rest = list(args)
        if not rest or rest[0].startswith("-"):
            deny("git はサブコマンドを直接書いてください（-C・--git-dir などの全体のオプションは通しません）")
        if rest[0] not in GIT_READ:
            deny(f"git {rest[0]} は読み取りのコマンドではありません")
    elif prog == "gh":
        if args[:2] not in (["pr", "view"], ["pr", "diff"], ["pr", "checks"]):
            deny("gh は pr view・pr diff・pr checks だけを通します")
    elif prog not in SIMPLE:
        deny(f"{prog} は読み取りのコマンドとして許していません")
print("")
' 2>/dev/null)
rc=$?

if [ "$rc" -ne 0 ]; then
  echo "[guard-readonly-bash] 判定に失敗したため止めます。" >&2
  exit 2
fi
if [ -n "$reason" ]; then
  echo "[guard-readonly-bash] sub-review は読むだけのコマンドしか実行できません: $reason" >&2
  exit 2
fi
exit 0
