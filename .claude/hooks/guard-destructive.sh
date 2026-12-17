#!/usr/bin/env bash
# PreToolUse フック (matcher: Bash): 破壊的な git 操作と、秘密情報ファイルのコミットをブロックする。
#
# 解析と判定は、同じフォルダの Python（guard_destructive.py が、guard_destructive_lex.py・guard_destructive_git.py・guard_destructive_rules.py を読み込む）が行う。
# 読むのは単純なコマンドの並びだけで、それ以外の構文（サブシェル・コマンド置換・ヒアドキュメントなど）があり git の語があれば止める（DEV-313）。
# このファイルは、guard-merge.sh と同じ作りの薄い入口（Python を探して動かし、結果を CLI ごとの止め方に直す）。
# （DEV-312。それまでは bash の空白区切りの単語で解析していて、引用符・コマンド置換・行継続などの読み方の食い違いが、レビューのたびに見つかった）
#
# CLI ごとの止め方の違い（下の CLI の行だけが、claude 版と codex 版で違う）:
#   - claude: 標準エラーに理由を出して exit 2（settings.json の onFailure: "block" が、このフックの異常終了を止める）
#   - codex : 標準出力に {"hookSpecificOutput": {"hookEventName":"PreToolUse","permissionDecision":"deny", ...}} を出して exit 0。
#             Codex は、フックが 0・2 以外で終わるとコマンドをそのまま実行する（fail open）ので、異常終了も deny の JSON に直す
#
# permissions/approval_policy の網をくぐり抜けられる形を、1 枚重ねて止める層（AI の通常の取り違えを止めるためのもので、
# 悪意のある入力に耐える境界ではない。真の強制が必要なら sandbox を使う）。
#   捕捉できる:   既定のブランチ（main・master・origin/HEAD が指すブランチ）への push、force push、push --all / --mirror、@{push} の行き先、
#                 push・commit の --no-verify、reset --hard、clean、秘密情報らしいファイル（.env 系・.pem・.key・secrets.json・secrets/）のコミット
#                 （同じ呼び出しの git add・commit -a・パス指定も）。シェルの文法どおりに読む（引用符・コマンド置換・バッククォート・
#                 サブシェル・if/for/while の中・{ }・行継続・コメント・リダイレクト・ヒアドキュメント・sh -c・eval）。
#                 git の語は、説明の文章と分かる場所（echo の引数・commit のメッセージなど）以外では、ラッパー・ssh・xargs の後ろも含めて解析する。
#                 操作先は、git -C・cd・pushd のリテラルのパスだけ解き、解けない形（変数・--git-dir・GIT_DIR など）は止める
#                 git -c / --config-env の設定は、無害なキー（user.*・color.*・advice.*・core.quotepath・init.defaultBranch）だけ通し、
#                 それ以外は、どのサブコマンドでも止める（DEV-360。人が決めた範囲。2026-12-13）。xargs が実行時に足す引数は、読み取りの
#                 サブコマンド（status・log・diff・show・ls-files・rev-parse）だけ通し、それ以外の git は止める（DEV-360）。
#                 awk・sed は「読む形」だけ通し、外は止める（人が決めた範囲。2026-12-13）:
#                   sed: オプションは -n -E -r -s -u -z -i -e -f。スクリプトはアドレス（行番号・$・/正規表現/・範囲・!）と p d q Q n N g G h H x l =・s・y・{ } だけ
#                        （s のフラグは g p i I m M と数字。e・w・r・a・i・c・b・t は、読む形の外）
#                        -i の次の語は、端末の sed を調べず、空・. ・~ で始まる語なら接尾辞（BSD）、p・1d など英数字だけの語は GNU か BSD か決められないので止め、
#                        それ以外はスクリプト（GNU）としても、-i の次の次の語がスクリプト（BSD）としても読み、どちらかが読む形の外なら止める。
#                        -i の次の語しか無い形も止める。GNU の sed -i 's/a/b/' f は止まるので -i.bak か -e を使う（DEV-360・WS-1233）
#                   awk: system()・コマンドへのパイプ・getline のコマンド、除算か正規表現か曖昧な / の中の | は止める。
#                        gawk の拡張（コードの @・-i/-l/-W・--include/--load）も止める（DEV-360）
#   捕捉できない: 変数で git の引数を作る形（git push origin "$BRANCH" で $BRANCH が main）、git のエイリアス、remote.<名前>.push の設定で
#                 行き先を変えた push、ファイルに書いてから実行する形、awk・sed のスクリプトファイル（-f）、読めない参照（origin/HEAD など。git が不在と答える）
#
# 誤検知したときは、内容を確認のうえ別ターミナルで手動実行してください。

CLI=claude

# この hook は UTF-8 で書いてある。ロケールが eucJP・SJIS だと、bash が日本語の文字列を壊す（制御文字が混ざる・構文エラーになる）ので、
# バイト列のまま扱う C に固定する。Python には -X utf8 を付けて、UTF-8 で読み書きさせる（WS-427）
export LC_ALL=C

# Python 3.7 以上を、実際に動かして選ぶ（Windows の python3 は Microsoft Store を開くだけの偽物のことがあり、command -v では見分けられない）
python_bin=""
for py in python3 python; do
  if "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 7) else 1)' >/dev/null 2>&1; then
    python_bin="$py"
    break
  fi
done

# 文字列を JSON の文字列の値にする。Python が無い・失敗するときは、固定の文面にする（止める返事の JSON が壊れない）
json_fallback='"[guard-destructive] 破壊的な git 操作かどうかを確かめられないため止めます。"'
json_string() {
  local encoded=""
  if [ -n "$python_bin" ]; then
    encoded=$("$python_bin" -X utf8 -c 'import json, sys; sys.stdout.buffer.write(json.dumps(sys.argv[1].encode("utf-8", "replace").decode("utf-8"), ensure_ascii=False).encode("utf-8"))' "$1" 2>/dev/null) || encoded=""
  fi
  [ -n "$encoded" ] || encoded="$json_fallback"
  printf '%s\n' "$encoded"
}

deny() {
  local reason="$1"
  [ -z "${2:-}" ] || reason="$1 -> $2"
  case "$CLI" in
    codex)
      printf '{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":%s}}\n' "$(json_string "$reason")"
      exit 0 ;;
    *)
      printf 'BLOCKED: %s\n' "$1" >&2
      [ -z "${2:-}" ] || printf '  -> %s\n' "$2" >&2
      exit 2 ;;
  esac
}

# 異常終了を止める側に倒す（codex。上の説明）。deny は自分で exit するので、ここには来ない
fail_closed() {
  local status=$?
  trap - EXIT
  [ "$status" -ne 0 ] || exit 0
  case "$CLI" in
    codex) deny "hook が予期せず終了しました（終了コード ${status}）。破壊的な git 操作かどうかを確かめられないため止めます。" \
                "もう一度実行するか、ユーザーが ! を付けて実行してください。" ;;
  esac
  exit "$status"
}
trap fail_closed EXIT
trap 'exit 143' TERM

input=$(cat)

# Python が無い・古いときの簡易判定（文字列の grep。コマンドの読み取りをしないので、よくある形だけを止める）
if [ -z "$python_bin" ]; then
  if printf '%s' "$input" | grep -qE 'git[^;&|]*[[:space:]]reset[^;&|]*--hard'; then
    deny "git reset --hard は禁止です（未コミットの変更が失われます）。" "git stash で退避するか、変更を確認してから個別に戻してください。"
  fi
  if printf '%s' "$input" | grep -qE 'git[^;&|]*[[:space:]]clean' \
     && ! printf '%s' "$input" | grep -qE 'git[^;&|]*[[:space:]]clean[^;&|]*([[:space:]]-[a-zA-Z]*n|--dry-run)'; then
    deny "git clean は禁止です（未追跡ファイルが失われます）。" "git clean -n で対象を確認し、必要なら手動で削除してください。"
  fi
  if printf '%s' "$input" | grep -qE 'git[^;&|]*[[:space:]]push[^;&|]*[[:space:]:/+](main|master)([[:space:]"'"'"'\\;&|:^~]|$)'; then
    deny "既定のブランチ（main/master 等）への push は禁止です。" "ブランチを切って push してください: git switch -c <branch> && git push -u origin <branch>"
  fi
  if printf '%s' "$input" | grep -qE 'git[^;&|]*[[:space:]]push[^;&|]*[[:space:]](--force|-[a-zA-Z]*f[a-zA-Z]*)([[:space:]"'"'"'\\;&|]|$)'; then
    deny "force push は禁止です。" "巻き戻すなら --force-with-lease を使うか、新しいブランチに push してください。"
  fi
  if printf '%s' "$input" | grep -qE 'git[^;&|]*[[:space:]](commit|push)[^;&|]*--no-verify|git[^;&|]*[[:space:]]commit[^;&|]*[[:space:]]-[a-zA-Z]*n'; then
    deny "git commit / push の --no-verify (-n) は禁止です（フックを飛ばします）。" "フックが要求するチェックを先に通してからコミット・push してください。"
  fi
  # 簡易判定では、シェルの引用符・行継続・操作先などを読めない。確かめられない git の操作は止める（fail-closed）。
  # - も語の境目として数える（-git・git-upload-pack なども止める。DEV-313）。github などの別の語は通す。git を含まないコマンドは通す
  if printf '%s' "$input" | grep -qE '(^|[^A-Za-z0-9_])git([^A-Za-z0-9_]|$)'; then
    deny "Python 3.7 以上が見つからないため、git のコマンドが安全かどうかを確かめられません。" \
         "Python 3.7 以上を入れてください（python3 が動くことを確かめてください）。急ぐときは、ユーザーが ! を付けて実行してください。"
  fi
  exit 0
fi

# 解析の本体は別ファイル。読めなければ、確かめられないので止める。フォルダに移って相対名で渡す（Windows の Git Bash の、パスの変換に頼らない。WS-467）
start_pwd="$PWD"
here="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"            # CDPATH があると、cd が行き先を表示して、パスが 2 つになる
for f in guard_destructive.py guard_destructive_lex.py guard_destructive_git.py guard_destructive_rules.py; do
  [ -r "$here/$f" ] || deny "コマンドの解析に使うファイル（${f}）が読めません。破壊的な git 操作かどうかを確かめられないため止めます。" \
                            "テンプレートを同期し直してください。"
done
# Windows の Python は、名前だけの実行ファイルを今のフォルダ（hook のフォルダ）から先に探すので、Git Bash 付属の cygpath を絶対パスで渡す（DEV-367）。
# 親から継いだ値は使わない。Git Bash でない端末では空で、Python 側は使わない
cygpath_bin=""
if [ -x /usr/bin/cygpath.exe ]; then cygpath_bin="$(/usr/bin/cygpath -m /usr/bin/cygpath.exe)"; fi
analysis=$(cd "$here" && printf '%s' "$input" | GUARD_DESTRUCTIVE_PWD="$start_pwd" GUARD_DESTRUCTIVE_CYGPATH="$cygpath_bin" "$python_bin" -X utf8 -I guard_destructive.py)
analysis_status=$?

# 解析が例外で落ちると出力が空になり、そのままでは通してしまう。確かめられなかったものとして止める
[ "$analysis_status" -eq 0 ] || deny "コマンドの解析に失敗しました（Python の終了コード ${analysis_status}）。破壊的な git 操作かどうかを確かめられないため止めます。" \
                                      "もう一度実行するか、ユーザーが ! を付けて実行してください。"

# 結果は、1 行（deny<TAB><理由><TAB><直し方>）か空。外部コマンドに頼らず、bash の read で読む
while IFS=$'\t' read -r kind message hint; do
  [ "$kind" = deny ] && deny "$message" "$hint"
done <<< "$analysis"
exit 0
