#!/usr/bin/env bash
# Stop フック: 最後のアシスタントの応答が英語だけのとき、日本語で書き直すよう知らせて止める（WS-934）。
# AGENTS.md の「出力言語」を規範だけに頼らず、機械的に知らせる（AGENTS.md の「仕組みへの昇格の提案」）。
# 判定: 最後の応答の本文（入力の last_assistant_message。公式の案内どおり transcript は読まない。Stop の時点では
#   最後の応答がまだ書かれていないことがあるため）の全体に、日本語（かな・カタカナ・漢字。半角・拡張・互換・補助平面を
#   含む）が 1 文字も無く、英単語（I・a など 1 文字の語も数える）が 8 語以上あるときだけ止める。
#   コード・URL も除かずに数える（Markdown を読み取る処理は、端の場合が尽きず、誤りが見逃しや誤って止めることになるため
#   持たない。WS-934 のレビュー 9 回の結果）。日本語の説明の無いコードだけの応答も止まるが、1 回書き直すだけで終わる
#   （止めた直後の再実行では止めない）。「OK」「Done.」などの短い応答は止めない。
# 止めないとき: stop_hook_active が true（止めた直後の再実行。無限ループを防ぐ）、入力が読めない、解析に失敗、
#   python3 が動かない端末、last_assistant_message の無い版。いずれも終了コード 0 で何も出さない。
# 無効にする: 環境変数 AI_JAPANESE_GUARD=0
# しきい値: 環境変数 AI_JAPANESE_MIN_WORDS（既定 8。英単語がこの数以上のときだけ対象。数でなければ既定）

[[ "${AI_JAPANESE_GUARD:-}" == 0 ]] && exit 0
python3 -I -c "" >/dev/null 2>&1 || exit 0  # Windows の python3 は Microsoft Store を開くだけの偽物のことがある

min_words="${AI_JAPANESE_MIN_WORDS:-}"
[[ "$min_words" =~ ^[0-9]{1,6}$ ]] || min_words=8
min_words=$((10#$min_words))

# 標準入力はそのまま Python に渡す。止めるときだけ JSON を出し、それ以外は何も出さない
AI_JAPANESE_MIN_WORDS_RESOLVED="$min_words" python3 -I -c '
import json, os, re, sys

# かな・カタカナ（繰り返し記号・ゟヿ・半角・拡張・Kana Extended-B・補助平面のかなを含む。区切りの中黒・゠は除く）・漢字（拡張・互換・部首・補助平面を含む）・々〆〇 など
JAPANESE = re.compile(r"[ぁ-ゟァ-ヺー-ヿｦ-ﾟㇰ-ㇿ\U0001AFF0-\U0001B16F⺀-⿟々-〇〡-〩〱-〵〻㐀-䶿一-鿿豈-﫿\U00020000-\U0003FFFF]")
# ラテン文字（基本・Latin-1・拡張 A〜E・IPA・拡張追加・合字 ﬁ など・全角英字。ベトナム語の ạ など）
LATIN = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u02af\u1e00-\u1eff\u2c60-\u2c7f\ua720-\ua7ff\uab30-\uab6f\ufb00-\ufb06\uff21-\uff3a\uff41-\uff5a"
LETTER = "[" + LATIN + "][" + LATIN + "\u0300-\u036f]*"
WORD = re.compile(LETTER + r"(?:[\x27\u2019\u2010\u2011-]" + LETTER + ")*")  # ラテン文字の語（結合アクセントを含む）

def main():
    data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if not isinstance(data, dict) or data.get("stop_hook_active") is True:
        return
    text = data.get("last_assistant_message")
    if not isinstance(text, str) or not text.strip():
        return  # 最後の応答の本文が無い版・空の応答は判定しない
    min_words = int(os.environ.get("AI_JAPANESE_MIN_WORDS_RESOLVED", "8"))
    if JAPANESE.search(text):
        return  # 日本語が 1 文字でもあれば止めない
    # 語はラテン文字（アクセント付き・結合アクセントを含む）の並び。語の中の 1 つのアポストロフィ・ハイフン（改行しない
    # ハイフンを含む）だけでつなぐ（-- や記号では切る）。キリル文字など、ほかの文字は英単語に数えない
    if len(WORD.findall(text)) >= min_words:
        # 非 ASCII を逃がして出す（標準出力の文字コードが日本語を表せない端末でも書ける）
        sys.stdout.write(json.dumps({"decision": "block", "reason": "応答が英語になっています。AGENTS.md の「出力言語」に従い、同じ内容を日本語で書き直してください（コードだけの応答なら、日本語の説明を添えてください）。"}))

try:
    main()
except Exception:
    pass
' 2>/dev/null
exit 0
