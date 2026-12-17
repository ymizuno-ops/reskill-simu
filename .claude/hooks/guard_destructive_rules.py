"""guard-destructive.sh の入口が使う、シェルの読み取りの結果をたどる側（DEV-312・DEV-313）。

lex（シェルの字句解析）が読み取った単純なコマンドの並びをたどり、git の呼び出しと操作先を集めて、
git 側（guard_destructive_git.py）の check に渡す。
  - 操作先: 作業ディレクトリ（cwd）と、git -C・cd・pushd で変わる先。リテラルのパスだけ解き、解けない形は止める
  - 中を読まない形（lex の problems・文字列を実行するコマンド）は、コマンドのどこかに git の語があれば止める（DEV-313）
4 つのコピー（.claude/hooks・claude-code/.claude/hooks・.codex/hooks・codex/.codex/hooks）で同一にする。
"""
import os
import posixpath
import re
import subprocess
import sys

lex = sys.modules["guard_destructive_lex"]
gitrules = sys.modules["guard_destructive_git"]
Deny = gitrules.Deny

SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
# 文字列・ファイルをシェルのコードとして実行するコマンド（中は読まない。git の語があれば止める）
RUNNERS = {"eval", "source", ".", "ssh"}
EXPORTERS = {"export", "declare", "typeset", "readonly", "local"}
# 説明の文章（値を表示・検索するだけ）として読むコマンド。引数の git は、コマンドとして解析しない（gh は PR・課題のタイトルや本文）
INERT = {"echo", "printf", "grep", "egrep", "fgrep", "rg", "cat", "head", "tail", "wc", "ls", "diff", "cmp", "gh"}
# 自分のスクリプトの中でコマンドを実行できるもの（awk の system()・パイプ、sed の e コマンド・s の e フラグ）。
# スクリプトに実行の形があれば、書かれた語によらず止める（語の分割で検査をすり抜けられるため。DEV-359）
SCRIPTERS = {"awk", "gawk", "mawk", "nawk", "sed", "gsed"}
# --- awk・sed のスクリプトを読む（DEV-359）。正規表現の当てはめでは、除算と正規表現・アドレス・オプションの形の違いで取りこぼすので、
# --- 字句を順に読む。読み切れない形（未知のオプション・コマンド）は、止める側に倒す。
# オプションの表: 値を取る短いオプション（値は同じ語の残りか次の語）、値を取らないもの、残りの語が値になるもの（値は同じ語だけ）
SED_VALUE_SHORT, SED_FLAG_SHORT, SED_ATTACHED_SHORT = "ef", "nsuzrE", "i"
SED_SUFFIX_RE = re.compile(r"|[.~].*", re.S)                          # sed -i の次の語が、バックアップの接尾辞とみなす形（空・. か ~ で始まる語。GNU のスクリプトとしては不正で、実行しない）
SED_BARE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]*")                          # sed -i の次の語が、接尾辞にもスクリプト（p・1d など）にも読める裸の語。どちらか決められない
AWK_VALUE_SHORT, AWK_FLAG_SHORT, AWK_ATTACHED_SHORT = "FvfeEilW", "bcCghnNPrsStVMO", "dDLop"
# 長いオプション（前方一致で曖昧でなければ受理される）。値: "script"（スクリプト）・"file"（ファイル）・"value"（その他の値）・""（値なし）
SED_LONG = {"expression": "script", "file": "file", "regexp-extended": "", "quiet": "", "silent": "", "in-place": "",
            "null-data": "", "separate": "", "unbuffered": "", "help": "", "version": "", "zero-terminated": ""}      # 人が決めた読む形のオプションの長い名前だけ（--follow-symlinks・--debug・-l・-b などは、読む形の外）
AWK_LONG = {"source": "script", "file": "file", "exec": "file", "include": "value", "load": "value", "assign": "value",
            "field-separator": "value", "traditional": "", "posix": "", "re-interval": "", "lint": "", "lint-old": "", "dump-variables": "",
            "optimize": "", "no-optimize": "", "profile": "", "sandbox": "", "characters-as-bytes": "", "bignum": "", "version": "",
            "help": "", "use-lc-numeric": "", "non-decimal-data": "", "csv": "", "gen-pot": "", "pretty-print": "", "debug": "", "copyright": ""}
# awk で、/ の直前にあれば、除算でなく正規表現の始まりになる記号（除算は被演算子の後ろにしか来ない）
AWK_REGEX_AFTER = set("{};(,~!&|=<>?:+-*%^[\n")      # [ の直後（配列の添字の始まり）も、被演算子の前なので、/ は正規表現（DEV-360）


# awk で、後ろの / が正規表現の始まりになる語（print /x|y/ など。直前の 1 文字でなく、語として読む）
AWK_REGEX_WORDS = {"print", "printf", "return", "else", "do"}      # どの awk でも予約語のものだけ（gawk だけの case は、変数名として除算になりうるので、曖昧として両方を調べる）
POSIX_CLASS = re.compile(r"\[:(?:alpha|digit|alnum|upper|lower|space|blank|punct|print|graph|cntrl|xdigit):\]")


def _awk_scan(program, choices, gawk=False):
    """awk のプログラムを字句に分け、文字列・/正規表現/・コメントを読み飛ばして、コマンドを実行する形があるかを調べる。
    (実行の形があるか, 曖昧な / の数) を返す。
    / が、除算か正規表現かは、直前の記号・語で決める。直前が記号（{ ; ( , ~ ! = など）か print などの語なら正規表現。直前が被演算子
    （英数字・) ・] ・" など）や後置の ++ -- なら曖昧で、choices の n 番目（n は、曖昧な / の出てきた順）が True なら正規表現、
    False（または足りない）なら除算として読む"""
    s, n, i, prev, prev2, word, cur, code, amb = program, len(program), 0, "", "", "", "", [], 0

    def skip_regex(k):                                              # k は、開く / のすぐ後。閉じる / のすぐ後を返す
        in_bracket = False
        while k < n:
            if s[k] == "\\":
                k += 2
                continue
            if s[k] == "[" and not in_bracket:                     # [ ] の中は、/ も文字。[^ や []（] が最初なら文字）を読む
                in_bracket = True
                k += 1
                k += 1 if s[k:k + 1] == "^" else 0
                k += 1 if s[k:k + 1] == "]" else 0
                continue
            if in_bracket:
                m = POSIX_CLASS.match(s, k)                         # [:digit:] は 1 つの単位（既知の名前だけ。その ] で外側の [ ] は閉じない）
                if m:
                    k = m.end()
                    continue
            if s[k] == "]":
                in_bracket = False
            elif s[k] == "/" and not in_bracket:
                break
            k += 1
        return k + 1

    while i < n:
        c = s[i]
        if c == "\\" and s[i + 1:i + 2] == "\n":
            i += 2                                                  # コードの中の行継続（\ と改行）は、同じ式の続き。字句として数えない
            continue
        if c == "#":
            while i < n and s[i] != "\n":
                i += 1
            if s[i - 1:i] == "\\":
                return True, amb, False                             # コメントの末尾の \ は、行継続かどうか処理系で違う。読めない形として止める
            continue
        if c == '"':
            i += 1
            while i < n and s[i] != '"':
                i += 2 if s[i] == "\\" else 1
            i += 1
            code.append('""')
            prev2, prev, word, cur = prev, '"', "", ""
            continue
        if c == "/":
            postfix = prev != "" and prev in "+-" and prev2 == prev
            is_regex = ((prev == "" or prev in AWK_REGEX_AFTER) and not postfix) or word in AWK_REGEX_WORDS or (gawk and word == "case")
            if not is_regex:
                amb += 1
                is_regex = amb - 1 < len(choices) and choices[amb - 1]
            if is_regex:
                i = skip_regex(i + 1)
                code.append("//")
                prev2, prev, word, cur = prev, "/", "", ""
                continue
        code.append(c)
        if c.isalnum() or c == "_":
            cur += c
            word = cur
        elif c.isspace():
            cur = ""
        else:
            cur, word = "", ""
        if c == "\n" or not c.isspace():
            prev2, prev = prev, c
        i += 1
    text = "".join(code)
    found = re.search(r"(?<![A-Za-z0-9_])system\s*\(", text) is not None or re.search(r"(?<!\|)\|(?!\|)", text) is not None
    return found, amb, re.search(r"@\s*[A-Za-z_]", text) is not None      # gawk の間接呼び出し・@load・@include は、@ の直後が識別子。@/正規表現/ は実行でない（DEV-360）


def awk_has_exec(program):
    """awk のプログラムに、コマンドを実行する形（system()・コマンドへのパイプ・コマンドからの getline）があるか。
    曖昧な / は、除算か正規表現かの読みの組み合わせ（最大 8 か所で 2^8 通り）をすべて調べ、どれかに実行の形があれば止める。
    曖昧な / が 9 か所以上なら、読みを決められないので止める（どちらが正しいか決められない形は、止める側に倒す。DEV-359）。
    正規表現の中の | や、文字列の中の | は、パイプでない"""
    return _awk_any(program, False, 0) or _awk_any(program, True, 2)


def _awk_any(program, gawk, which):
    """曖昧な / の読みの組み合わせをすべて調べ、どれかで _awk_scan の which 番目（0: 実行の形・2: コードの @）が真か。
    gawk=True は、gawk の読み（case は予約語で、後ろの / は正規表現）。@ は gawk だけの構文なので、この読みで調べる（case /@/: を止めない。DEV-360）"""
    first = _awk_scan(program, (), gawk)
    if first[which]:
        return True
    if first[1] > 8:
        return True
    for mask in range(1, 1 << first[1]):
        if _awk_scan(program, tuple(bool(mask >> k & 1) for k in range(first[1])), gawk)[which]:
            return True
    return False


def sed_pattern(delim):
    """sed の正規表現（区切りは delim）の部分。\\ のエスケープ・[ ] の中（区切りも文字）・[:alpha:] を 1 つの単位として読む"""
    d = re.escape(delim)
    return r"(?:[^%s\\\[\n]|\\.|\[\^?\]?(?:\[:[a-z]+:\]|[^\]\n])*\])*" % d


# sed の「読む形」。許す形だけを文法で書き、外は、実行できるかどうかによらず止める（e・w・r・a・i・c・b・t・: などは読む形にない）。
#   アドレス: 行番号・$・first~step・/正規表現/（I・M）と、その範囲（コンマの前後の空白可）・+N・~N、! の否定
#   コマンド: p d q Q n N g G h H x l =（q・Q・l は数字付き可）、s（区切りは / | , : @ %、フラグは g p i I m M と数字だけ）、y、{ }
SED_DELIMS = "/|,:@%#!~^&=+-_.<>?*'\"`"                         # s・y の区切りに使える記号（英数字・空白・\ ・; ・{ } 以外の、よく使うもの）
_SED_ADDR1 = r"(?:\d+(?:~\d+)?|\$|/%s/[IM]*)" % sed_pattern("/")
_SED_ADDR = r"(?:%s(?:[ \t]*,[ \t]*(?:%s|\+\d+|~\d+))?)?[ \t]*!?[ \t]*" % (_SED_ADDR1, _SED_ADDR1)
_SED_S = "|".join(r"s%s%s%s(?:[^%s\\\n]|\\.|\\\n)*%s[gpiImM0-9]*" % (re.escape(d), sed_pattern(d), re.escape(d), re.escape(d), re.escape(d))
                  for d in SED_DELIMS)
_SED_Y = "|".join(r"y%s(?:[^%s\\\n]|\\.)*%s(?:[^%s\\\n]|\\.)*%s" % ((re.escape(d),) * 5) for d in SED_DELIMS)
_SED_CMD = re.compile(_SED_ADDR + r"(?:(?:[pdnNgGhHx=]|[qQl]\d*|%s|%s)(?=[ \t\n;}]|$)|[{}])" % (_SED_S, _SED_Y))


def sed_script_ok(script):
    """sed のスクリプトが、読む形（上の文法）の中か。外なら False（読み切れないので、止める側に読む）。
    読む形には、コマンドを実行するもの（e コマンド・s の e フラグ・w・r など）が無いので、中なら実行はない"""
    s, i, n = script, 0, len(script)
    while i < n:
        while i < n and s[i] in " \t\n;":
            i += 1
        if i >= n:
            break
        m = _SED_CMD.match(s, i)
        if not m or m.end() == i:
            return False
        i = m.end()
    return True


def resolve_long(name, table):
    """長いオプションの名前を、完全一致か、曖昧でない前方一致で引く。引けなければ None"""
    if name in table:
        return name
    found = [k for k in table if k.startswith(name)]
    return found[0] if name and len(found) == 1 else None


def script_texts(kind, args, bsd=True):
    """awk・sed の引数から、(スクリプトの文字列の一覧, 読み切れないオプションがあるか) を返す。-e・--expression・--source の値と、
    オプションのあとの最初の語（-e・-f が無いとき）がスクリプトで、残りの語はファイル名。動的な語も、見える形のまま調べる。
    -e が語に連結した形（-es/x/y/）、短いオプションのまとめ書き、長いオプションの前方一致を読む"""
    is_sed = kind == "sed"
    value_short, flag_short, attached_short = (SED_VALUE_SHORT, SED_FLAG_SHORT, SED_ATTACHED_SHORT) if is_sed else \
        (AWK_VALUE_SHORT, AWK_FLAG_SHORT, AWK_ATTACHED_SHORT)
    longs = SED_LONG if is_sed else AWK_LONG
    scripts, unknown, seen, i, n = [], False, False, 0, len(args)
    while i < n:
        t = args[i].text
        if t == "--":
            if not seen and i + 1 < n:
                scripts.append(args[i + 1].text)
            break
        if t.startswith("--"):
            name, eq, value = t[2:].partition("=")
            full = resolve_long(name, longs)
            if full is None:
                unknown = True
            elif not is_sed and full in ("include", "load"):
                unknown = True                                      # gawk の --include・--load（DEV-360）
            elif longs[full]:
                if not eq:
                    i += 1
                    value = args[i].text if i < n else None
                if longs[full] == "script" and value is not None:
                    scripts.append(value)
                seen = seen or longs[full] in ("script", "file")
        elif t.startswith("-") and t != "-":
            j = 1
            while j < len(t):
                ch, rest = t[j], t[j + 1:]
                if ch in value_short:
                    value = rest
                    if not rest:
                        i += 1
                        value = args[i].text if i < n else None
                    if ch == "e" and value is not None:
                        scripts.append(value)
                    seen = seen or ch in "efE"
                    if not is_sed and ch in "ilW":
                        unknown = True                              # gawk の -i・-l（include・load）と -W（長いオプションの別の書き方）。拡張がコマンドを実行しうる（DEV-360）
                    break
                if ch in attached_short:
                    if is_sed and ch == "i" and not rest and i + 1 < n and args[i + 1].static and SED_SUFFIX_RE.fullmatch(args[i + 1].text):
                        i += 1                                      # sed -i ''・-i .bak：BSD の接尾辞（GNU はスクリプトと読むが、.bak は不正で実行しない）。それ以外の次の語はスクリプトとして読む（GNU/BSD を端末で調べない。DEV-360）
                    elif is_sed and ch == "i" and not rest and i + 1 < n and args[i + 1].static and SED_BARE_RE.fullmatch(args[i + 1].text):
                        unknown = True                              # -i p・-i 1d：GNU ではスクリプト、BSD では接尾辞。どちらか決められないので止める（DEV-360）
                    elif is_sed and ch == "i" and not rest and i + 1 < n and not seen:
                        # -i 's/a/b/' file：GNU は 's/a/b/' がスクリプト、BSD（macOS 標準）は 's/a/b/' が接尾辞で、次の語（file）がスクリプト。
                        # どちらか決められないので、BSD の読み（-i の次の次の語がスクリプト）も調べ、読む形の外なら止める（WS-1233）
                        # BSD の読みは、次の語を接尾辞として飛ばし、残りを最初から読み直す（オプション・-e・最初の裸の語をスクリプトとする）
                        if not bsd:
                            unknown = True                          # 再読みの中の 2 つ目の -i：BSD ではその次の語も接尾辞になり、スクリプトの語がずれる。読み直すと -i の数に対して指数的に増えて hook の時間切れになるので、読めない形として止める（DEV-363）
                        else:
                            bsd_scripts, bsd_unknown = script_texts(kind, args[i + 2:], bsd=False)
                            scripts.extend(bsd_scripts)
                            if bsd_unknown or not bsd_scripts:
                                unknown = True                      # BSD の読みで読めない・スクリプトが無い形（-i の次の語しか無いなど）は止める
                    break
                if ch not in flag_short:
                    unknown = True
                    break
                j += 1
        elif not seen:
            scripts.append(t)
            seen = True
        i += 1
    return scripts, unknown

# git -c / --config-env で、置いても無害な設定のキー（これ以外は、hook・別名・行き先を変えうるので、push・commit などで止める。DEV-359）
CONFIG_OK = ("user.", "color.", "advice.")
CONFIG_OK_KEYS = ("core.quotepath", "init.defaultbranch")       # 完全一致で通すキー
# 引数を実行時に足すラッパー（xargs）の後ろの git で、通すサブコマンド（読み取りだけ。足される引数は確かめられないので、これ以外は止める。DEV-360）
XARGS_READ_SUBS = ("status", "log", "diff", "show", "ls-files", "rev-parse")
# 引用した文字列（文章のこともある）の中で、それだけでは止めない形
PROSE_PROBLEMS = ("サブシェル・関数定義の ( )", "対応する ( の無い )")
GIT_CONFIG_ENV = ("GIT_CONFIG", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_PARAMETERS")
GIT_ENV = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR")
MAX_CANDIDATES = 8
# ラッパーごとの、値を別の語で取るオプション
WRAPPER_VALUE_OPTS = {
    "timeout": ("-k", "-s", "--kill-after", "--signal"), "nice": ("-n", "--adjustment"), "exec": ("-a",),
    "sudo": ("-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U", "-r", "-t", "-c"),
    "stdbuf": ("-i", "-o", "-e"), "ionice": ("-c", "-n", "-p", "-P", "-u"),
    "xargs": ("-I", "-n", "-P", "-L", "-s", "-E", "-a", "-d", "-J"),
}
WRAPPERS = {"env", "timeout", "nice", "nohup", "sudo", "command", "exec", "builtin", "time", "xargs", "stdbuf", "ionice"}


def xargs_replace_option(text):
    """xargs のオプションの語が、置換（-I・-i・-J・--replace とその前方一致 --r…）を含むか。短いオプションのまとめ書きは文字単位で読み、
    値を取るオプション（-E・-n など）に達したら、残りは値（-EFIN の I は置換でない）。xargs の長いオプションで r で始まるのは replace だけ"""
    if text.startswith("--"):
        return text.startswith("--r")
    for ch in text[1:] if text.startswith("-") else "":
        if ch in "IiJ":
            return True
        if "-" + ch in WRAPPER_VALUE_OPTS["xargs"]:
            return False
    return False


def option_width(name, text, values):
    """ラッパーのオプションの語が、値まで含めて何語か。xargs は、短いオプションのまとめ書き（-tn 1・-tI{}）を文字単位で読む
    （値を取る文字が来たら、残りがあれば同じ語の値、無ければ次の語が値。DEV-359）"""
    if name == "xargs" and text.startswith("-") and not text.startswith("--") and len(text) > 2:
        for j in range(1, len(text)):
            if "-" + text[j] in values:
                return 1 if j + 1 < len(text) else 2
        return 1
    return 2 if text in values else 1


def is_abs(path):
    return path.startswith("/") or (os.name == "nt" and re.match(r"[A-Za-z]:[/\\]", path) is not None)


def base(word):
    if not word.static:
        return ""
    text = word.text
    if word.raw.startswith("=") and len(text) > 1:
        text = text[1:]                                         # zsh の =git は git のパスに展開される（DEV-359）
    return os.path.basename(text)


def literal_path(word):
    """操作先に使えるリテラルのパスか。引用符・変数・展開文字・空白・~ を含む値は、止める（許す形を決めて、それ以外は止める）"""
    t = word.text
    if not word.static or not t or t.startswith("-") or not re.fullmatch(r"[A-Za-z0-9_./+@%=,:-]+", t):
        return None
    return t


# env のオプションで読む形（許す形）。これ以外（-S・まとめ書き・省略・未知のもの）は、中を読まない形として扱う
ENV_FLAGS = ("-i", "--ignore-environment", "-0", "--null", "-")
SHELL_STDIN, SHELL_OPTION = "%s に標準入力でコードを渡す形", "%s -c など、文字列を実行しうるオプション"     # シェルを止めた理由（DEV-352）


def script_reads_stdin(word, cwd):
    """スクリプト名が標準入力（- ・/dev・/proc の下。~/ を展開し、作業ディレクトリから正規化して見る）か、確かめられない動的な語なら True"""
    if not word.static and not re.fullmatch(r"~/[^$`*?\[\]{};&|()<>]*", word.raw):
        return True                                             # 引用していない ~/ で始まるパス（後ろの引用は可）のほかの動的な語は、-c かもしれない
    t = word.text
    if t == "-":
        return True                                             # bash - ./x.sh の - （オプションの終わり）も止める側に読む（既知の制限）
    p = os.path.expanduser(t) if not word.static else t        # 引用した "~/x" は、展開しない（相対パス）
    if ".." in p.split("/") or (not is_abs(p) and cwd is None):
        return True                                             # .. はリンクで行き先がずれる。cd の行き先が確かめられないときの相対パスも読めない
    full = p if is_abs(p) else os.path.join(cwd, p)
    if os.name == "nt":
        full = full.replace("\\", "/")                          # os.path.normpath は区切りを \ にして、下の /dev/ の判定が当たらない（DEV-367）
    p = "/" + posixpath.normpath(full).lstrip("/").lower()      # macOS は大文字小文字を区別しない
    return p in ("/dev", "/proc") or p.startswith(("/dev/", "/proc/"))


def shell_runs_string(args, cwd):
    """シェルが文字列を実行しうるなら理由の文。スクリプト名の前が許す形（-x・-e・-u・-v・-l・--norc・-o <値> など）だけで、標準入力でなければ None"""
    def operand(word):
        if not script_reads_stdin(word, cwd):
            return None
        tilde = not word.static and re.fullmatch(r"~/[^$`*?\[\]{};&|()<>]*", word.raw)
        return SHELL_OPTION if not word.static and not tilde else SHELL_STDIN
    i, from_stdin = 0, False                                    # -s: オペランドはスクリプト名でなく引数で、コードは標準入力
    while i < len(args):
        t = args[i].text
        if t == "--" and args[i].static:
            return SHELL_STDIN if from_stdin or i + 1 >= len(args) else operand(args[i + 1])   # -- の次は、- で始まってもスクリプト名
        if not args[i].static or t == "-" or not t.startswith(("-", "+")):
            if from_stdin:                                      # -s のあとは引数（標準入力）。動的な語（"$OPT"）は -c かもしれない
                return SHELL_OPTION if not args[i].static and not re.fullmatch(r"~/[^$`*?\[\]{};&|()<>]*", args[i].raw) else SHELL_STDIN
            return operand(args[i])                             # スクリプト名（そのあとはスクリプトの引数）
        if t in ("-o", "+o"):
            i += 2
        elif re.fullmatch(r"[-+][xeuvl]+", t) or t in ("--norc", "--noprofile", "--login"):
            i += 1
        elif re.fullmatch(r"-[xeuvl]*s[xeuvl]*", t):            # -s と許す形だけのまとめ書き（-sB などは下の -c などの理由）
            from_stdin, i = True, i + 1                         # あとに -c があれば、-c の理由にする
        else:
            return SHELL_OPTION
    return SHELL_STDIN                                          # スクリプト名が無い: 標準入力のコードを実行する


def git_alias(word, head=False):
    """git-<サブコマンド>（git-push・…/git-core/git-commit など）ならサブコマンド。引数の位置では、引用したコマンドの並びを名前と読まない"""
    name = os.path.basename(word.text) if re.fullmatch(r"[A-Za-z0-9_.-]+", re.sub(r"[\"']", "", word.raw).rsplit("/", 1)[-1]) else base(word)   # "$D/git-push" も読む
    name = name if head or not re.search(r"[\s;&|<>]", word.text) else ""
    sub = name[4:] if name.startswith("git-") else ""
    return sub if sub in gitrules.GIT_SUBCOMMANDS else None


def as_git(words):                                              # git-push <引数…> を git push <引数…> の語の並びにする
    git_word, sub_word = lex.Word(), lex.Word()
    git_word.text = git_word.raw = "git"
    sub_word.text = sub_word.raw = git_alias(words[0], head=True)
    return [git_word, sub_word] + words[1:]


def git_env_name(text):
    """X=1 の代入が GIT_ で始まる変数なら、その名前（git の操作先・設定を変えうる。DEV-313 で GIT_DIR などの 4 つから広げた）"""
    name = text.split("=", 1)[0].rstrip("+")
    return name if name.startswith("GIT_") else ""


class Analyzer:
    def __init__(self, cwd, query, text=""):
        self.cwd = cwd
        self.query = query
        self.text = text        # コマンド全体（中を読まない形があるとき、git の語を探す）
        self.invs = []          # (種類, 操作先の一覧, オプション, 位置引数)

    def run(self, items):
        inherited = [k for k in GIT_ENV + GIT_CONFIG_ENV if os.environ.get(k)]
        count = os.environ.get("GIT_CONFIG_COUNT", "")
        count = int(count) if count.isdigit() else 0                          # git は、件数より前のキーだけを読む
        inherited += ["GIT_CONFIG_KEY_%d" % n for n in range(count)
                      if not os.environ.get("GIT_CONFIG_KEY_%d" % n, "").lower().startswith(("user.", "init."))]       # GIT_CONFIG_COUNT 方式の設定は、操作先に関わるキーだけ見る（user.*・init.* は無害）
        state = {"cands": [self.cwd], "cd_bad": "", "cdpath": bool(os.environ.get("CDPATH")),
                 "env_bad": "継承した環境変数 %s で操作先が変わります" % inherited[0] if inherited else ""}
        for cmd in items:
            local = {"env_bad": "", "cd_bad": "", "cdpath": state["cdpath"]}
            self.assign_env(cmd.assigns, bool(cmd.words), state, local)
            if cmd.words:
                self.dispatch(cmd.words, state, local)
        gitrules.check(self.invs, self.query)

    def unsupported(self, name):
        """文字列を実行するコマンドなど、中を読まない形。git の語などがあれば止める（無ければ、そのコマンドは判定しない）"""
        if lex.risky(self.text):
            raise unsupported_deny(name)

    @staticmethod
    def assign_env(assigns, has_words, state, local):
        """先頭の代入（X=1 git …）を、操作先の判定に反映する。代入だけの行は、以降に持ち越す"""
        for a in assigns:
            name = a.text.split("=", 1)[0].rstrip("+")
            if git_env_name(a.text):
                local["env_bad"] = "環境変数 %s で操作先・設定が変わります" % name
                if not has_words:
                    state["env_bad"] = local["env_bad"]
            elif name == "CDPATH":
                local["cdpath"] = True
                if not has_words:
                    state["cdpath"] = True

    def strip_wrappers(self, words, local):
        """env・timeout・nice などのラッパーを、オプションと値ごと読み飛ばす。(コマンド名の位置, 読み取りを続けるか) を返す"""
        i = 0
        while i < len(words) and base(words[i]) in WRAPPERS:
            name = base(words[i])
            i += 1
            if name == "env":
                while i < len(words):
                    t = words[i].text
                    raw = words[i].raw
                    if not words[i].static and (re.search(r"\$\{?@|\[@\]", raw) or not re.fullmatch(r'[A-Za-z_]\w*\+?="(?:[^"\\]|\\.)*"|"[A-Za-z_]\w*\+?=(?:[^"\\]|\\.)*"', raw)):
                        # env $OPT … は確かめられない。"…" で囲んだ代入（LANG="$LANG"・"LANG=$LANG"）だけ読む（A=$X・"$@" は複数の引数になりうる）
                        self.unsupported("env のあとの動的な語")
                        return len(words), False
                    if t == "--":
                        i += 1                                       # オプションの終わり。そのあとの代入（X=1）は、コマンド名の前なら有効
                        continue
                    if t in ("-C", "--chdir") or (t.startswith("-C") and len(t) > 2) or t.startswith("--chdir="):
                        local["cd_bad"] = "env -C で作業ディレクトリが変わります"
                        i += 2 if t in ("-C", "--chdir") else 1
                    elif t in ("-u", "--unset"):
                        i += 2
                    elif t in ENV_FLAGS or t.startswith("--unset=") or (t.startswith("-u") and len(t) > 2):
                        i += 1
                    elif t.startswith("-"):                          # -S・-iS・--split など、許す形でないオプション
                        if re.search(r"git|push|commit|reset|clean", t):
                            raise unsupported_deny("env のオプション")       # -Sgit status のように、オプションにつなげた文字列（値は理由に出さない）
                        self.unsupported("env のオプション")
                        return len(words), False
                    elif lex.ASSIGN_RE.match(t):
                        if git_env_name(t):
                            local["env_bad"] = "環境変数 %s で操作先・設定が変わります" % git_env_name(t)
                        i += 1
                    else:
                        break
                continue
            values = WRAPPER_VALUE_OPTS.get(name, ())
            while i < len(words) and words[i].text.startswith("-"):
                if name == "command" and words[i].text in ("-v", "-V"):
                    return len(words), False                         # command -v git は、表示するだけ
                if name == "xargs" and xargs_replace_option(words[i].text):
                    local["xargs_replace"] = True                    # 置換文字列が、git のあとの語（サブコマンドの一部・オプション・引数）に入る（DEV-359）
                i += option_width(name, words[i].text, values)
            if name == "timeout" and i < len(words):
                i += 1                                               # 時間
            if name == "xargs":
                local["xargs"] = True                                # 引数が実行時に足される（DEV-359）
        return i, True

    def dispatch(self, words, state, local):
        i, go = self.strip_wrappers(words, local)
        if not go or i >= len(words):
            return
        head, name, args = words[i], base(words[i]), words[i + 1:]
        if name == "git":
            self.git(words[i:], state, local)
        elif git_alias(head, head=True):                         # git-push … は git push … として判定する（DEV-352）
            self.git(as_git(words[i:]), state, local)
        elif name in ("cd", "pushd", "popd"):
            self.cd(name, args, state, local)
        elif name in EXPORTERS:
            for a in args:
                if git_env_name(a.text):
                    state["env_bad"] = "環境変数 %s で操作先・設定が変わります" % git_env_name(a.text)
                elif a.text.split("=", 1)[0].rstrip("+") == "CDPATH":
                    state["cdpath"] = True
        elif name in RUNNERS:
            self.unsupported("文字列・ファイルを実行するコマンド %s" % name)
        elif name in SHELLS:
            # cd の行き先の候補のどれかで標準入力なら止める（行き先が分からなければ相対パスは読まない）。bash x.sh "引数" は読まない
            unknown = bool(state["cd_bad"] or local["cd_bad"])
            reason = next((r for r in (shell_runs_string(args, None if unknown else d) for d in state["cands"]) if r), None)
            if reason:
                self.unsupported(reason % name)
        elif name == "gh" and args and args[0].text == "alias":
            self.unsupported("gh alias（--shell で別のコマンドを実行する別名を作れる）")     # DEV-352
        elif name in SCRIPTERS:
            self.scripter(name, args)
        elif name in INERT:
            pass
        elif not head.static:
            if any(a.static and a.text in ("push", "commit", "reset", "clean") for a in args):
                raise Deny("コマンドを解析できない形です（動的なコマンド名で git の操作らしい語がある）。",
                           "git を直接書いてください（変数・コマンド置換でコマンド名を作らない）。")
        else:
            for k, a in enumerate(args):                             # 未知のコマンドの引数にある git は、コマンドとして解析する
                if base(a) == "git":
                    self.git(args[k:], state, local)
                elif git_alias(a, head=True):                        # "/My Dir/git-push" --force …: 元の引数の並びのまま git として読む
                    self.git(as_git(args[k:]), state, local)
                if re.search(r"[\s;&|<>]", a.text) and lex.has_words(a.text, "git"):     # - に接した git（git-push など）も読む（DEV-352）
                    self.quoted(a.text, state, local)               # watch "git push" のように、文字列で渡したコマンド

    @staticmethod
    def scripter(name, args):
        """awk・sed のスクリプトが、読む形の外なら止める。sed は文法（sed_script_ok）の外、awk は system()・パイプ・読めない / があれば。
        読み切れないオプションも止める。スクリプトのファイル（-f）や、変数で作ったスクリプトの中身は読めない（既知の制限）"""
        kind = "sed" if "sed" in name else "awk"
        scripts, unknown = script_texts(kind, args)
        hint = ""
        if kind == "sed" and any(a.static and re.match(r"-[A-Za-z]*i", a.text) for a in args):
            hint = "。sed -i は GNU と BSD で次の語の読みが違うので、-i.bak（GNU・BSD 共通。接尾辞を付ける）にし、スクリプトは -e で渡す（WS-1233）"
        if unknown:
            raise unsupported_deny("%s の読めないオプション%s" % (name, hint))
        for text in scripts:
            if (not sed_script_ok(text)) if kind == "sed" else awk_has_exec(text):
                raise unsupported_deny("%s のスクリプトの、読む形の外（コマンドの実行を含みうる形）%s" % (name, hint))

    def quoted(self, text, state, local):
        """引用した 1 つの引数を、単純なコマンドの並びとして読む。どこで実行されるか（ssh 先・別の作業ディレクトリ）は確かめられないので、
        push・commit は操作先を確かめられないものとして止める（gh pr create --title "… git …" のような文章は、git の操作でなければ通す）"""
        items, problems = lex.parse(text)
        syntax = [p for p in problems if p not in PROSE_PROBLEMS]       # 文章によくある括弧は、git の操作の語が無ければ止めない
        if (syntax and lex.risky(text)) or (problems and ("$'" in text or lex.has_words(text, "push|commit|reset|clean"))):
            raise unsupported_deny("引用した文字列の中の %s" % (syntax or problems)[0])
        inner = dict(state, cands=list(state["cands"]), env_bad=state["env_bad"] or local["env_bad"],
                     cd_bad=state["cd_bad"] or local["cd_bad"] or "引用した文字列のコマンドは、どこで実行されるか確かめられません")
        for cmd in items:
            inner_local = {"env_bad": "", "cd_bad": "", "cdpath": inner["cdpath"]}
            self.assign_env(cmd.assigns, bool(cmd.words), inner, inner_local)
            if cmd.words:
                self.dispatch(cmd.words, inner, inner_local)

    def cd(self, name, args, state, local):
        if name == "popd":
            state["cd_bad"] = "popd で作業ディレクトリが変わります"
        elif len(args) != 1:
            state["cd_bad"] = "cd の引数がありません" if not args else "cd の引数が複数あります（zsh の 2 引数の cd など）"
        elif args[0].text.startswith(("-", "+")):
            state["cd_bad"] = "cd・pushd のオプション・- ・+N（ディレクトリスタック）で作業ディレクトリが変わります"
        else:
            p = literal_path(args[0])
            if p is None:
                state["cd_bad"] = "cd の行き先を静的に確かめられません（%s）" % args[0].raw
            elif ".." in p:
                state["cd_bad"] = "cd の行き先に .. が含まれます（シンボリックリンク越しの論理パスは確かめられません。git -C <dir> を使ってください）"
            elif not is_abs(p) and not p.startswith("./") and p != "." and local["cdpath"]:
                state["cd_bad"] = "CDPATH があると、cd の相対パスの行き先を確かめられません（./ を付けるか絶対パスにしてください）"
            else:
                for c in list(state["cands"]):
                    x = p if is_abs(p) else c + "/" + p
                    if x not in state["cands"]:
                        state["cands"].append(x)
                if len(state["cands"]) >= MAX_CANDIDATES:
                    state["cd_bad"] = "cd が多すぎて、行き先の候補（%d 以上）を確かめられません" % MAX_CANDIDATES

    def git(self, words, state, local):
        """git の呼び出しの、グローバルオプション（-C など）と操作先を読み、止める規則が見るサブコマンドなら記録する"""
        i, cpaths, bad = 1, [], local["env_bad"] or local["cd_bad"] or state["cd_bad"] or state["env_bad"]
        dynamic, cfg = "", ""
        while i < len(words):
            w = words[i]
            t = w.text
            if not w.static:
                dynamic = dynamic or w.raw
                bad = bad or "git の引数を静的に確かめられません（%s）" % w.raw
            elif t == "-C" or (t.startswith("-C") and len(t) > 2):
                value = words[i + 1] if t == "-C" and i + 1 < len(words) else None
                if t != "-C":
                    value = lex.Word()
                    value.text = t[2:]
                p = literal_path(value) if value is not None else None
                if p is None:
                    bad = bad or "git -C の値を静的に確かめられません（%s）" % (value.raw if value is not None and value.raw else t)
                else:
                    cpaths.append(p)
                i += 2 if t == "-C" else 1
                continue
            elif t in ("-c", "--config-env") or t.startswith("--config-env="):
                value = words[i + 1] if t in ("-c", "--config-env") and i + 1 < len(words) else None
                spec = t.split("=", 1)[1] if t.startswith("--config-env=") else (value.text if value is not None and value.static else None)
                key = spec.split("=", 1)[0].lower() if spec is not None else None
                if key is None and value is not None:                # user.name="$USER"・"user.name=$USER" のように、値の全体が 1 つの引用符で囲まれていて、キーが確定していれば、値だけが動的
                    m = re.fullmatch(r"([A-Za-z0-9._-]+)=(?:\"(?:[^\"\\]|\\.)*\"|'[^']*')", value.raw) or \
                        re.fullmatch(r"\"([A-Za-z0-9._-]+)=(?:[^\"\\]|\\.)*\"", value.raw)
                    key = m.group(1).lower() if m else None
                if key is None or not (key.startswith(CONFIG_OK) or key in CONFIG_OK_KEYS):
                    cfg = cfg or "git の設定を -c・--config-env で変えています（キーは、認証情報を含みうるので表示しません）"
                i += 2 if t in ("-c", "--config-env") else 1
                continue
            elif t in ("--namespace", "--super-prefix"):
                i += 2
                continue
            elif t in ("--git-dir", "--work-tree"):
                bad = bad or "%s で操作先が変わります" % t
                i += 2
                continue
            elif t.startswith(("--git-dir=", "--work-tree=")):
                bad = bad or "%s で操作先が変わります" % t.split("=")[0]
            elif not t.startswith("-"):
                break
            i += 1
        if i >= len(words):
            if dynamic:
                raise Deny("git のサブコマンドを静的に確かめられません（%s）。" % dynamic, "git のサブコマンドを直接書いてください（変数・コマンド置換で作らない）。")
            if local.get("xargs"):
                raise Deny("xargs が git のサブコマンドを実行時に足します（DEV-359）。", "xargs を使わず、サブコマンドを書いて git を直接実行してください。")
            return
        sub, args = words[i].text, words[i + 1:]
        if dynamic and sub not in gitrules.GIT_SUBCOMMANDS:
            raise Deny("git のサブコマンドを静的に確かめられません（%s）。" % dynamic, "git のサブコマンドを直接書いてください（変数・コマンド置換で作らない）。")
        if cfg:      # 無害なキー（CONFIG_OK）以外は、どのサブコマンドでも止める（実行を伴うキーを数えない。DEV-360）
            raise Deny("%s。pre-push などの hook・別名・push の行き先が変わりえます（DEV-359）。" % cfg,
                       "-c を外して実行してください（user.* などの無害な設定は通ります）。")
        if local.get("xargs_replace"):
            raise Deny("xargs の置換（-I・-i・-J・--replace）で、git のサブコマンド・オプション・引数が実行時に決まります（DEV-359）。",
                       "xargs の置換と git は組み合わせず、引数を書いて git を直接実行してください。")
        if local.get("xargs") and sub not in XARGS_READ_SUBS:           # 引数・サブコマンドが実行時に足される形
            raise Deny("xargs が実行時に足す引数は、git %s の操作先として確かめられません（DEV-359）。" % sub,
                       "xargs を使わず、引数を書いて git を直接実行してください。")
        dirs = state["cands"]
        for p in cpaths:
            dirs = [p if is_abs(p) else d + "/" + p for d in dirs]
        if sub in ("push", "commit") and bad:
            raise Deny("git push / git commit の操作先のリポジトリを静的に確かめられない形です（%s）。" % bad,
                       "リテラルのパスで git -C <dir> ... を使うか、その場所で実行してください（変数・引用符・空白・cd の行き先の変数・--git-dir・GIT_DIR は使わない）。")
        read = gitrules.read_args(sub, args)
        if read is not None:
            self.invs.append((sub, list(dirs), read[0], read[1]))


def unsupported_deny(name):
    return Deny("この hook が読まない形（%s）があり、git の操作を確かめられません。" % name,
                "単純なコマンドの並び（; && || |）に分けて実行してください。コミットメッセージは、ファイルに書いて git commit -F <ファイル> か、複数の -m で渡してください。")


def evaluate(command, cwd):
    """コマンドを判定する。止めるときは Deny を投げる"""
    items, problems = lex.parse(command)
    if problems and lex.risky(command):
        raise unsupported_deny(problems[0])
    Analyzer(cwd, gitrules.Query(), command).run(items)
