#!/usr/bin/env bash
# PreToolUse フック (matcher: "Read"):
# 大きさの閾値（既定 24KB。おおよそ 350 行。coding-standards のファイルの上限に合わせる）を超えるファイルを、範囲を指定せずに
# 丸ごと読む呼び出しを止める（WS-884）。トークンの節約のため。CLAUDE.md に書くだけでは守られにくいので、フックで止める
# （AGENTS.md の「仕組みへの昇格の提案」）。止めても、AI が範囲を指定して読み直せば済む（人の操作は増えない）。
# 節約のためのフックなので、確かめられないときは通す（onFailure が block なので、失敗すると全部の Read が止まる）。
#
# ファイルは開かない（WS-951）。この hook は Read の権限の判定より前に動くので、中身を読んで行数を数えると、
# 読み取りを拒否したファイル（.env など）も開いてしまう。判定には大きさ（stat）だけを使い、止めたメッセージにも、
# そのファイルの大きさは出さない（分かるのは「閾値を超えるかどうか」だけ）。
#
# 通すもの: offset・limit・pages の付いた Read、閾値以下のファイル、テキストでない拡張子（PDF・画像・ノートブックなど）、
#   テンプレートの既定の拒否（.env・.env.*・*.pem・*.key・secrets.json・secrets/**）に当たりうるファイル（大きさも見ない）、
#   途中か最後にリンクがあるパス（参照先を開かずには確かめられないため）、
#   Windows など dir_fd と O_NOFOLLOW が使えない端末のすべての Read（確かめた先と大きさを見る先がずれないと保証できないため）、
#   無いファイル・フォルダ・末尾に / の付いたパス（Read のエラーに任せる）、python3 が動かない端末の入力（JSON を確実に読めないため）
# 閾値: 環境変数 AI_READ_MAX_KB（KB 単位。0 で止めない。数でなければ既定）
# 捕捉できないもの: Bash の cat・sed などでの読み込み（このフックは Read だけを見る）

# <値> <既定> → 十進数の正の整数（先頭ゼロも十進数。数でなければ既定。18 桁を超えれば大きな数として扱う）
decimal() {
  local value="$1" fallback="$2"
  [[ "$value" =~ ^[0-9]+$ ]] || { printf '%s' "$fallback"; return; }
  value="${value#"${value%%[!0]*}"}"
  [[ -n "$value" ]] || { printf '0'; return; }
  [[ "${#value}" -le 15 ]] || value=999999999999999
  printf '%s' "$((10#$value))"
}

limit_kb=$(decimal "${AI_READ_MAX_KB:-}" 24)
[[ "$limit_kb" -eq 0 ]] && exit 0

python3 -c "" >/dev/null 2>&1 || exit 0  # Windows の python3 は Microsoft Store を開くだけの偽物のことがある

# 入力を読み、止めるときだけ、読もうとしたパスと末尾の印 # を書く（何も書かなければ通す）
# 標準入力はそのまま Python に渡す（シェルの変数に入れると生の NUL が消え、壊れた入力が読める形に変わるため）
blocked=$(python3 -I -c '
import json, os, sys
try:
    data = json.loads(sys.stdin.buffer.read().decode("utf-8"))  # 端末の既定の文字コード（Windows の CP932 など）に頼らない
except Exception:
    sys.exit(0)
if not isinstance(data, dict) or data.get("tool_name") != "Read":
    sys.exit(0)
tool_input = data.get("tool_input")
if not isinstance(tool_input, dict) or not isinstance(tool_input.get("file_path"), str):
    sys.exit(0)
path = tool_input["file_path"]
if "\0" in path:
    sys.exit(0)  # NUL はファイルの名前に入らない。Read のエラーに任せる
if any(tool_input.get(name) is not None for name in ("offset", "limit", "pages")):
    sys.exit(0)
if path.endswith("/"):
    sys.exit(0)  # 末尾に / の付いたパスはフォルダとして開かれる。ファイルなら Read のエラーに任せる（WS-964。フォルダは元から通す）

SECRET_DIR = "secrets"

def secret_name(name):
    # テンプレートの既定の拒否に当たりうる名前か（例外の .env.example なども当てる。当てすぎても、止めずに通すだけ）
    name = name.lower()
    return (name == ".env" or name.startswith(".env.") or name.endswith(".pem") or name.endswith(".key")
            or name == "secrets.json")

TEXTLESS = (".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".svg", ".tif", ".tiff", ".heic", ".ipynb")

# パスを 1 段ずつ、リンクをたどらずに確かめ、最後のファイルの大きさを返す。通すときは None
# - 途中か最後にリンクがあれば、参照先を開かずには確かめられないので通す
# - secrets のフォルダを通る・最後の名前が既定の拒否に当たりうるなら、大きさを見る前に通す
# - 開いたフォルダからの相対（dir_fd と O_NOFOLLOW）でたどるので、確かめた先と大きさを見る先がずれない
def components(raw):
    if not raw.startswith("/"):
        raw = os.getcwd() + "/" + raw  # getcwd はリンクを解いた実際のパス。.. で作業フォルダより上にも行けるよう、/ からたどる
    return "/", [part for part in raw.split("/") if part]

def size_posix(start, parts):
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    stack = [os.open(start, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))]
    try:
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            if part == ".":
                continue
            if part == "..":
                if len(stack) > 1:
                    os.close(stack.pop())
                continue
            if last:
                if secret_name(part) or part.lower().endswith(TEXTLESS):
                    return None
                info = os.stat(part, dir_fd=stack[-1], follow_symlinks=False)
                return info.st_size if stat.S_ISREG(info.st_mode) else None
            if part.lower() == SECRET_DIR:
                return None
            info = os.stat(part, dir_fd=stack[-1], follow_symlinks=False)
            if not stat.S_ISDIR(info.st_mode):
                return None  # リンク・フォルダでないもの
            stack.append(os.open(part, flags, dir_fd=stack[-1]))
        return None  # 最後が . や ..（フォルダ）
    finally:
        for fd in stack:
            os.close(fd)

if os.name == "nt" or os.stat not in os.supports_dir_fd or os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
    sys.exit(0)  # Windows など、フォルダからの相対でリンクをたどらずに確かめられない端末では判定しない
try:
    import stat
    start, parts = components(path)
    if not parts:
        sys.exit(0)
    size = size_posix(start, parts)
    if size is None or size <= int(sys.argv[1]) * 1024:
        sys.exit(0)
    output = (path + "#").encode("utf-8")
except (OSError, ValueError, UnicodeEncodeError, NotImplementedError):
    sys.exit(0)  # 大きさを確かめられない・ファイルの名前にならないパスは通す（Read に任せる）
sys.stdout.buffer.write(output)
' "$limit_kb" 2>/dev/null)

[[ -n "$blocked" ]] || exit 0
path="${blocked%#}"  # 末尾の印は、コマンド置換がパスの末尾の改行を消さないように付けたもの

printf 'BLOCKED: %s は %sKB を超える大きなファイルで、範囲を指定せずに読むと上限を超えます（トークンの節約）。\n' "$path" "$limit_kb" >&2
printf '  -> 先に Grep で必要な箇所の行番号を探し、Read に offset と limit を付けて、その部分だけを読んでください。\n' >&2
printf '     ファイル全体が本当に要るときは、limit を付けて読んでください（例: limit に 2000）。\n' >&2
exit 2
