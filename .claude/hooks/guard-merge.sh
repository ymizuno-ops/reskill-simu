#!/usr/bin/env bash
# PreToolUse フック (matcher: Bash): AI が PR をマージするコマンドを、dev-flow のマージの関門（merge-gate.sh）で確かめる。
# 関門が「可」で、関門が確かめたコミットに固定（--match-head-commit）したマージだけを通す。
# 人が GitHub の画面でマージする操作や、ユーザーが自分で `! gh pr merge` を実行する操作には関係しない。
#
# 確かめられないものは止める（安全な側に倒す）:
#   - 関門で確かめる: `gh pr merge <PR 番号> --match-head-commit <関門が確かめたコミット>`
#     （`sh -c`・`bash -c`・`eval`・環境変数の前置き・`env` の中も含む）
#   - 常に止める:
#     PR 番号でない指定（番号なし・ブランチ名・URL。URL は別のリポジトリを指せるため）、`-R` / `--repo`、
#     同じコマンドの中の `cd` / `pushd` と `GH_REPO` / `GH_HOST`（関門と実際のマージで対象のリポジトリがずれるため）、
#     API でのマージ（`gh api`・`curl` など。`/merge`・`/merges`・mergePullRequest・enablePullRequestAutoMerge・mergeBranch）、
#     コミットステータス・チェックランの作成（statuses/<sha>・check-runs を含むコマンドは、gh api・curl など何で呼んでも止める。CI の結果は scripts/ci-status.sh だけが付ける）、
#     `gh auth token`（トークンを取り出して gh の外から API を呼ぶ形）、
#     `gh alias` でマージを言い換える設定、
#     コマンド名を変数・コマンド置換で作り（$G pr merge 7・$(echo gh) pr merge 7）、引数に pr・merge・api・alias の語がある形、
#     解析しきれない形（`$(...)`・バッククォート・`timeout` / `nice` など gh の前のラッパー・シェルに渡すヒアドキュメントの中など）に
#     「pr merge」がある場合、
#     `xargs` / `parallel` から gh を呼ぶ形（引数が標準入力から来るため、何を実行するか見えない）、
#     同じコマンドにインタープリタ（python・node・perl・ruby・php・pwsh など）があり、その引数・標準入力のヒアドキュメント・
#     パイプで渡す文字列に `gh` や `api.github.com` がある形（プログラムの中から gh を呼べるため。パスの一部の gh-sync.py などは数えない）
#   - 照合は、生の文字列ではなく引用符を外したトークンで行う（`gh pr me"rge"` のように引用符で分けた書き方も捕まえるため）
#   - 見ない: シェル以外に渡すヒアドキュメントの本文、git commit -m・gh pr create --body などの文章の値
#     （中に `$(` やバッククォートが無いもの）。PR の本文などに書いた「gh pr merge」で止めないため
#
# gh のラッパー（hook と同じ設定フォルダ（.claude・.codex・.agents）の bin/gh がある環境だけ）: PATH の先頭に置いたラッパーが、どう組み立てた gh でも本物の引数の配列を受け取り、
# この hook に「gh <引数…>」の1行として渡して同じ基準で確かめる（SessionStart の session-path.sh が AI の Bash コマンドの PATH に足す）。
# ラッパーを迂回できる形（本物の gh の絶対パス、hash -p・ln・cp などでの別名への固定、PATH の上書き・取り消し・前への追加、command -p・env -i）は、
# gh を呼ぶコマンド（名前を変数・置換で組み立てたコマンドを含む）と一緒にあれば止める。
# ラッパーが無い環境では、この規則は働かない。ラッパーを PATH に足す方法は CLI ごとに違う: claude は SessionStart の session-path.sh、
# codex は PreToolUse の wrap-path.sh（コマンドの先頭に PATH=<ラッパーの場所>:$PATH を足して書き換える）。
# wrap-path.sh が足す先頭の PATH=<ラッパーの場所>:$PATH（この hook と同じ場所の bin。環境変数 GUARD_WRAPPER_DIR）は、迂回にならないので止めない。
# ラッパーでも捕捉できない: Write ツールで書いたスクリプトの中の絶対パス・PATH の上書き（bash x.sh の文字列からは見えない）、
# 本物の gh を別の名前へリンク・コピーしてから別のコマンドで呼ぶ形（ln・cp の引数は止めるが、既にあるリンクは見えない）、
# 本物の gh のパスの最後をワイルドカード・変数・置換で書く形（/opt/homebrew/bin/g?）と、それを hash -p・ln で固定する形、
# 拡張が gh を使わず API を直接呼ぶ形
#
# 関門は、hook の入力にあるコマンドを実行する場所（cwd）で動かす。分からなければ止める。
# 関門のスクリプトの場所: 環境変数 DEV_FLOW_MERGE_GATE、なければ各 CLI のスキルの置き場所
# （~/.claude/skills・~/.agents/skills）の dev-flow/merge-gate.sh
# Python 3 が無いときは、マージらしい文字列があれば止める。
# gh のサブコマンド・gh api の宛先に、シェルが展開する文字（$ ` * ? [ { ~）があるときも止める（gh pr $c 7・gh pr `echo merge` 7・…/mer{ge,}）。
# gh api の宛先は、gh の目印（{owner} など）と「キー=値」の問い合わせだけを許し、書き込みかどうかに関係なく確かめる。
# 捕捉できない: gh を g と h に分けて代入する形（a=g; b=h; $a$b）、配列・for・read・printf -v で gh を変数に入れる形、
# 空の変数を連結した値（X=gh$E・X=${E}gh）、ドル引用符のエスケープ（X=$ の後ろに \x67h を引用符で囲んだ形）、大文字（X=GH）、ヒアストリング（<<<gh）、
# command -pv gh のように command のオプションを重ねた形（代入の値の比較は、変数・引用符・エスケープ・大文字小文字を正規化しない。誤検知が増えるため）、引数がその場に見えない形
# （set -- pr $c 1; $G "$@"・f() { $G "$@"; }; f pr $c 1・gh や git という名前の関数。シェルの文字列の解析では塞ぎきれない）、既にある gh のエイリアス、ファイルから読む API の本文（gh api --input・-F query=@file）、
# ファイルに書き出してから実行する形（Write ツールや別のコマンドで書いたスクリプトを bash / python <ファイル> で動かす。
# Bash を通らない書き込みを hook は見られず、実行時に中身を読むとテストのスクリプトまで止めるため、既知の限界として受け入れる）。
#
# 2 つの CLI（claude・codex）で同じファイルを使う（中身が同じことはテストで確かめる）。第1引数で CLI を指定する（省略時は claude）:
#   claude      : 入力は tool_input.command と cwd。止めるときは標準エラーに理由を出して終了コード 2
#   codex       : 入力は claude と同じ。止めるときは標準出力に hookSpecificOutput.permissionDecision = "deny" の JSON
#
# hook の異常終了は止める側に倒す（WS-422）。Codex は hook が終了コード 0・2 以外で終わるとコマンドをそのまま実行する（fail open。
# codex-cli 0.165.0 の実機で確認。公式にも失敗時に止める設定は無い）。そのため、codex では、この hook が 0 以外で
# 終わるとき（途中のコマンドの失敗・TERM での打ち切り）に、終了の処理で deny の JSON を出して 0 で終わる。claude は settings.json の
# onFailure: "block" が受けるので変えない。bash が起動できない・KILL で打ち切られたときは、この hook では防げない。
# 解析の Python が例外で落ちたとき（出力が空になる）も、通さずに止める（claude・codex とも）。
# hook の入力を JSON のオブジェクトとして読めないときも止める（WS-427）。入力は、Python の文字コードの設定によらず UTF-8 で読む。

# この hook は UTF-8 で書いてある。ロケールが eucJP・SJIS だと、bash が日本語の文字列を壊す（制御文字が混ざる・構文エラーになる）ので、
# バイト列のまま扱う C に固定する（WS-427）。Python には -X utf8 を付けて、UTF-8 で読み書きさせる
export LC_ALL=C

CLI="${1:-claude}"
case "$CLI" in claude|codex) ;; *) CLI=claude ;; esac

python_bin=""
for py in python3 python; do
  if "$py" -c 'import sys; sys.exit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
    python_bin="$py"
    break
  fi
done

GATE="${DEV_FLOW_MERGE_GATE:-}"
if [ -z "$GATE" ]; then
  GATE="$HOME/.claude/skills/dev-flow/merge-gate.sh"
  for candidate in "$HOME/.claude/skills" "$HOME/.agents/skills"; do
    if [ -f "$candidate/dev-flow/merge-gate.sh" ]; then
      GATE="$candidate/dev-flow/merge-gate.sh"
      break
    fi
  done
fi

# 文字列を JSON の文字列の値にする（改行・引用符・バックスラッシュを escape する）。
# Python が無い・途中から失敗するときは、理由を固定の文面にする（文字を扱わないので、止める返事の JSON が壊れない。WS-426）
json_fallback='"[guard-merge] Python が動かないため、PR のマージかどうかを確かめられません。マージは GitHub の画面で行ってください。"'
json_string() {
  local encoded=""
  if [ -n "$python_bin" ]; then
    encoded=$("$python_bin" -X utf8 -c 'import json, sys; sys.stdout.buffer.write(json.dumps(sys.argv[1].encode("utf-8", "replace").decode("utf-8"), ensure_ascii=False).encode("utf-8"))' "$1" 2>/dev/null) || encoded=""
  fi
  [ -n "$encoded" ] || encoded="$json_fallback"
  printf '%s\n' "$encoded"
}

# 異常終了を止める側に倒す（codex。上の WS-422 の説明）。deny は自分で exit するので、ここには来ない
fail_closed() {
  local status=$?
  trap - EXIT
  [ "$status" -ne 0 ] || exit 0
  case "$CLI" in
    codex)
      deny "hook が予期せず終了しました（終了コード ${status}）。PR のマージかどうかを確かめられないため止めます。" \
           "マージは GitHub の画面で行うか、ユーザーが ! gh pr merge <番号> で実行してください。" ;;
  esac
  exit "$status"
}
trap fail_closed EXIT
trap 'exit 143' TERM

deny() {
  local reason="$1"
  [ -z "${2:-}" ] || reason="$1
  -> $2"
  case "$CLI" in
    codex)
      printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":%s}}\n' \
        "$(json_string "[guard-merge] $reason")"
      exit 0 ;;
    *)
      echo "[guard-merge] $reason" >&2
      exit 2 ;;
  esac
}

input=$(cat)

# Python 3.6 以前は対象外（UTF-8 モードが無く、C ロケールでは解析の本文の日本語を読めない。WS-427）。理由を伝えて止める
if [ -n "$python_bin" ] && ! "$python_bin" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 7) else 1)' >/dev/null 2>&1; then
  python_bin=""
  json_fallback='"[guard-merge] Python が古いため（3.7 以上が必要です）、PR のマージかどうかを確かめられません。Python を更新してください。マージは GitHub の画面で行えます。"'
  deny "Python が古いため（3.7 以上が必要です）、PR のマージかどうかを確かめられません。" \
       "Python を更新してください。マージは GitHub の画面で行えます。"
fi

if [ -z "$python_bin" ]; then
  if printf '%s' "$input" | grep -qiE 'pr[[:space:]]+merge|/statuses/[^[:space:]]|/check-runs|gh[[:space:]]+auth[[:space:]]+token|/merges?([^[:alnum:]_.-]|$)|mergePullRequest|enablePullRequestAutoMerge|mergeBranch'; then
    deny "Python 3 が見つからないため、PR のマージかどうかを確かめられません。" \
         "マージは GitHub の画面で行うか、ユーザーが ! gh pr merge <番号> で実行してください。"
  fi
  exit 0
fi

# コマンドを解析し、1行1件で出す: "cwd<TAB><場所>" / "deny<TAB><理由>" / "merge<TAB><対象><TAB><--match-head-commit の値>"
GUARD_WRAPPER=0
GUARD_WRAPPER_DIR=""
if [ -x "$(cd "$(dirname "$0")" && pwd)/../bin/gh" ]; then
  GUARD_WRAPPER=1
  GUARD_WRAPPER_DIR="$(cd "$(dirname "$0")/../bin" && pwd -P)"
fi
# 解析の本体は別ファイル。Windows（Git Bash）は引数と環境変数の合計に上限があり、約 32,000 バイトのプログラムを python -c で渡すと Argument list too long になる（WS-464）。
# 読めなければ、PR のマージかどうかを確かめられないので止める。-I は PYTHON* の環境変数と、カレントディレクトリからの読み込みを使わない
analyze_py="$(cd "$(dirname "$0")" && pwd)/guard-merge-analyze.py"
[ -r "$analyze_py" ] || deny "コマンドの解析に使うファイル（guard-merge-analyze.py）が読めません。PR のマージかどうかを確かめられないため止めます。" \
  "テンプレートを同期し直してください。マージは GitHub の画面で行うか、ユーザーが ! gh pr merge <番号> で実行してください。"
# Windows（Git Bash）は、パスに ' などを含むと、Python に渡すスクリプトのパスの変換が壊れて C:\c\... になり開けない（WS-467）。
# フォルダに移って相対名で渡し、パスの変換に頼らない。解析は process のカレントディレクトリを使わない（cwd は入力の JSON から読む）
analysis=$(cd "$(dirname "$analyze_py")" && printf '%s' "$input" | GUARD_WRAPPER="$GUARD_WRAPPER" GUARD_WRAPPER_DIR="$GUARD_WRAPPER_DIR" "$python_bin" -X utf8 -I guard-merge-analyze.py)
analysis_status=$?

# 解析が例外で落ちると出力が空になり、そのままでは通してしまう。確かめられなかったものとして止める（WS-422）
[ "$analysis_status" -eq 0 ] || deny "コマンドの解析に失敗しました（Python の終了コード ${analysis_status}）。PR のマージかどうかを確かめられないため止めます。" \
  "マージは GitHub の画面で行うか、ユーザーが ! gh pr merge <番号> で実行してください。"

# 解析は cwd の行を必ず出す。出力が空なのは解析が動かなかったときなので、通さない（WS-427）
[ -n "$analysis" ] || deny "コマンドの解析が結果を返しませんでした。PR のマージかどうかを確かめられないため止めます。" \
  "マージは GitHub の画面で行うか、ユーザーが ! gh pr merge <番号> で実行してください。"

deny_reason=$(printf '%s\n' "$analysis" | awk -F '\t' '$1 == "deny" { print $2; exit }')
[ -z "$deny_reason" ] || deny "$deny_reason"

printf '%s\n' "$analysis" | grep -q '^merge	' || exit 0

# 関門は、コマンドを実行する場所で動かす。場所が分からない・フォルダでないときは、別の場所で関門を動かさずに止める
run_dir=$(printf '%s\n' "$analysis" | awk -F '\t' '$1 == "cwd" { print $2; exit }')
[ -n "$run_dir" ] && [ -d "$run_dir" ] || deny "コマンドを実行する場所が分からない（またはフォルダではない）ため、マージの関門で確かめられません: ${run_dir:-（入力に無い）}" \
  "マージは GitHub の画面で行うか、ユーザーが ! gh pr merge <番号> で実行してください。"

printf '%s\n' "$analysis" | awk -F '\t' '$1 == "merge" { print $2 "\t" $3 }' | while IFS="	" read -r target match_head; do
  if ! printf '%s' "$target" | grep -qE '^[0-9]+$'; then
    deny "gh pr merge の対象が PR 番号ではないため、関門で確かめられません: $target" \
         "gh pr merge <PR 番号> --match-head-commit <コミット> のように番号で指定してください（URL は別のリポジトリを指せるため受け付けません）。"
  fi
  [ -f "$GATE" ] || deny "マージの関門（${GATE}）が見つかりません。" \
                         "skills/install.sh で dev-flow のスキルを入れるか、GitHub の画面でマージしてください。"
  gate_out=$(cd "$run_dir" && bash "$GATE" "$target" 2>&1)
  gate_status=$?
  if [ "$gate_status" -ne 0 ]; then
    deny "PR #$target はマージの関門を通りませんでした。
$gate_out" "承認レーンなら人が GitHub の画面でマージします。条件を満たせるなら、直してからもう一度確かめてください。"
  fi
  checked=$(printf '%s\n' "$gate_out" | sed -n 's/^対象のコミット: \([0-9a-f]\{40\}\)$/\1/p' | head -1)
  [ -n "$checked" ] || deny "マージの関門が、確かめたコミットを出力しませんでした。"
  if [ "$match_head" != "$checked" ]; then
    deny "マージを、関門が確かめたコミットに固定していません（関門の後に push されたコミットをマージしないため）。" \
         "gh pr merge $target --match-head-commit $checked のように付けて実行してください。"
  fi
done || exit 2

exit 0
