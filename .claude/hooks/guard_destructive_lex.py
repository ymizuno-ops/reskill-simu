"""guard-destructive.sh の入口が使う、シェルの字句解析（DEV-312・DEV-313）。

読むのは「単純なコマンドの並び」だけ（DEV-313）: 区切り（; && || | |& & 改行）・引用符（'…'・"…"・$'…'）・
バックスラッシュ・# のコメント・ふつうのリダイレクト・先頭の代入・変数（$X・${X}。動的な語）。
それ以外の構文（行継続・サブシェル・(( ))・コマンド置換・バッククォート・算術展開・ヒアドキュメント・ヒアストリング・
プロセス置換・コマンドの位置の予約語）は中を読まず、problems に名前を入れる（判定する側が、git の語があれば止める）。
中を読む作りは、入力の形が多く、レビューのたびに読み違いが見つかって収束しなかった（DEV-312。教訓 vqub）。
4 つのコピー（.claude/hooks・claude-code/.claude/hooks・.codex/hooks・codex/.codex/hooks）で同一にする。
"""
import re

# コマンドの位置にあるとき、対応しない構文として扱う語（if・for・case・{ … } など、複合コマンドの始まりと区切り）
RESERVED = {"if", "then", "else", "elif", "fi", "while", "until", "do", "done", "for", "in", "case", "esac",
            "function", "select", "!", "{", "}"}
ASSIGN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\+?=")
REDIRECT_RE = re.compile(r"(?:\d+)?(?:&>>|&>|>>|>\||>&|<&|<<<|<<-|<<|<>|>|<)")
FD_REDIRECT_RE = re.compile(r"\d+[<>]")
NUMERIC_ESCAPE_RE = re.compile(r"x([0-9A-Fa-f]{1,2})|([0-7]{1,3})|u([0-9A-Fa-f]{1,4})|U([0-9A-Fa-f]{1,8})")
ANSI_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "a": "\a", "b": "\b", "f": "\f", "v": "\v", "e": "\x1b",
                "\\": "\\", "'": "'", '"': '"'}


class Word:
    """1 つの語。text は、引用符・エスケープを外した値（動的な語は、展開前の文字を含む）"""
    __slots__ = ("text", "raw", "static", "is_assign")

    def __init__(self):
        self.text = ""
        self.raw = ""
        self.static = True
        self.is_assign = False


class Cmd:
    """単純コマンド。assigns は先頭の X=1 の代入、words はコマンド名と引数、extra はリダイレクトの対象の語"""
    __slots__ = ("words", "assigns", "extra", "pipe_next")

    def __init__(self):
        self.words = []
        self.assigns = []
        self.extra = []
        self.pipe_next = False  # 次のコマンドへパイプでつなぐ


class Parser:
    def __init__(self, s):
        self.s = s
        self.n = len(s)
        self.i = 0
        self.problems = []

    def unsupported(self, name):
        """対応しない構文を見つけた。名前を残し、読み取りは続ける（判定する側が、git の語があれば止める）"""
        if name not in self.problems:
            self.problems.append(name)

    def skip_blanks(self):
        s, n = self.s, self.n
        while self.i < n:
            if s[self.i] in " \t":
                self.i += 1
            elif s.startswith("\\\n", self.i):
                self.i += 2
            else:
                break

    def parse_list(self):
        s, n = self.s, self.n
        items = []
        cmd = Cmd()
        if "\\\n" in s:
            self.unsupported("行継続（\\ と改行）")       # \\ と改行・引用符の中との区別で、語のつながり方が変わる。1 行に書いてもらう

        def flush(pipe=False):
            nonlocal cmd
            if cmd.words or cmd.assigns or cmd.extra:
                cmd.pipe_next = pipe
                items.append(cmd)
                cmd = Cmd()

        while True:
            self.skip_blanks()
            if self.i >= n:
                break
            c = s[self.i]
            if c == "#":                                    # 語の先頭の # は、行末までコメント
                while self.i < n and s[self.i] != "\n":
                    self.i += 1
                continue
            if c in "\n;":
                self.i += 1
                flush()
                continue
            if c == "&" and not s.startswith("&>", self.i):
                self.i += 2 if s.startswith("&&", self.i) else 1
                flush()
                continue
            if c == "|":
                op = s[self.i:self.i + 2]
                self.i += 2 if op in ("||", "|&") else 1
                flush(pipe=op != "||")
                continue
            if c == "(":
                self.unsupported("(( ))" if s.startswith("((", self.i) else "サブシェル・関数定義の ( )")
                flush()
                self.skip_balanced(self.i)
                continue
            if c == ")":
                self.unsupported("対応する ( の無い )")
                self.i += 1
                flush()
                continue
            if c in "<>" or (c.isdigit() and FD_REDIRECT_RE.match(s, self.i)) or s.startswith("&>", self.i):
                self.read_redirect(cmd)
                continue
            w = self.read_word()
            if not cmd.words:                               # コマンド位置
                if w.static and w.text in RESERVED and not w.is_assign:
                    self.unsupported("予約語 %s" % w.text)
                    flush()
                    continue
                if w.is_assign:
                    cmd.assigns.append(w)
                    continue
            cmd.words.append(w)
        flush()
        return items

    def read_redirect(self, cmd):
        s = self.s
        if s.startswith(("<(", ">("), self.i):              # プロセス置換
            self.unsupported("プロセス置換 <( ) >( )")
            w = Word()
            w.static = False
            w.text = w.raw = "<(…)"
            self.skip_balanced(self.i + 1)
            (cmd.words if cmd.words else cmd.extra).append(w)
            return
        m = REDIRECT_RE.match(s, self.i)
        if not m:                                           # 読めない記号は、1 文字進める
            self.i += 1
            return
        op = m.group()
        if op.endswith("<<<"):
            self.unsupported("ヒアストリング <<<")
        elif op.endswith(("<<", "<<-")):
            self.unsupported("ヒアドキュメント <<")         # 本文から後ろは読まない（git などの語は、文字列全体の検査で止める）
            self.i = self.n
            return
        self.i = m.end()
        self.skip_blanks()
        cmd.extra.append(self.read_word())

    def read_word(self):
        s, n = self.s, self.n
        w = Word()
        start = self.i
        w.is_assign = bool(ASSIGN_RE.match(s, start))
        out = []
        while self.i < n:
            c = s[self.i]
            if c in " \t\n;&|()<>":
                break
            if c == "\\":
                if s.startswith("\\\n", self.i):
                    self.i += 2
                elif self.i + 1 < n:
                    out.append(s[self.i + 1])
                    self.i += 2
                else:
                    self.i += 1
            elif c == "'":
                j = s.find("'", self.i + 1)
                if j < 0:
                    self.unsupported("閉じていない引用符 '")
                    out.append(s[self.i + 1:])
                    self.i = n
                else:
                    out.append(s[self.i + 1:j])
                    self.i = j + 1
            elif c == '"':
                self.read_double(w, out)
            elif c == "$":
                self.read_dollar(w, out)
            elif c == "`":
                self.read_backtick(w, out)
            elif c in "*?[":
                w.static = False
                out.append(c)
                self.i += 1
            else:
                if (c == "~" and self.i == start) or (c == "{" and self.brace_expansion()):
                    w.static = False
                out.append(c)
                self.i += 1
        w.text = "".join(out)
        w.raw = s[start:self.i]
        return w

    def brace_expansion(self):
        """{a,b}・{1..3} のようなブレース展開か（空白・区切りに当たる前に、, か .. を含んで } で閉じる）"""
        j = self.s.find("}", self.i)
        if j < 0:
            return False
        inner = self.s[self.i + 1:j]
        return ("," in inner or ".." in inner) and not re.search(r"[\s;&|()<>]", inner)

    def read_double(self, w, out):
        s, n = self.s, self.n
        self.i += 1
        while self.i < n:
            c = s[self.i]
            if c == '"':
                self.i += 1
                return
            if c == "\\":
                nxt = s[self.i + 1:self.i + 2]
                if nxt in ('"', "\\", "$", "`"):
                    out.append(nxt)
                    self.i += 2
                elif nxt == "\n":
                    self.i += 2
                else:
                    out.append("\\")
                    self.i += 1
            elif c == "$":
                self.read_dollar(w, out, quoted=True)
            elif c == "`":
                self.read_backtick(w, out)
            else:
                out.append(c)
                self.i += 1
        self.unsupported('閉じていない引用符 "')

    def read_dollar(self, w, out, quoted=False):
        s, n = self.s, self.n
        nxt = s[self.i + 1:self.i + 2]
        if nxt == "'" and not quoted:                       # $'...'（ANSI-C。\ のエスケープが効く。二重引用符の中では、ただの文字）
            j = self.i + 2
            buf = []
            while j < n and s[j] != "'":
                if s[j] == "\\" and j + 1 < n:
                    m = NUMERIC_ESCAPE_RE.match(s, j + 1)
                    if m:
                        hexa = m.group(1) or m.group(3) or m.group(4)
                        buf.append(chr((int(hexa, 16) if hexa else int(m.group(2), 8)) % 0x110000))
                        j = m.end()
                    else:
                        buf.append(ANSI_ESCAPES.get(s[j + 1], "\\" + s[j + 1]))
                        j += 2
                else:
                    buf.append(s[j])
                    j += 1
            if j >= n:
                self.unsupported("閉じていない引用符 $'")
            out.append("".join(buf))
            self.i = min(j + 1, n)
        elif nxt == "(":                                    # $( ) と $(( ))
            w.static = False
            self.unsupported("算術展開 $(( ))" if s.startswith("$((", self.i) else "コマンド置換 $( )")
            out.append("$(…)")
            self.skip_balanced(self.i + 1)
        elif nxt == "{":                                    # ${X} だけを読む。演算（${X:-…} など）・置換・入れ子は、対応しない
            w.static = False
            j = s.find("}", self.i + 2)
            inner = s[self.i + 2:] if j < 0 else s[self.i + 2:j]
            if j < 0 or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[@*#?$!-]", inner):
                self.unsupported("${…} の展開の演算・置換")
            out.append("${…}")
            self.i = n if j < 0 else j + 1
        elif nxt == '"' and not quoted:                     # $"..."（bash のロケール翻訳の引用。中身がそのまま語になるので、静的な語として読まない。DEV-359）
            w.static = False
            self.unsupported('ロケール翻訳の引用 $"…"')           # git のオプション・ブランチ名に使われても読めないので、git の語があれば止める
            out.append("$")
            self.i += 1
        elif nxt and (nxt.isalnum() or nxt in "_@*#?-$!"):
            w.static = False
            j = self.i + 2
            if nxt.isalpha() or nxt == "_":
                while j < n and (s[j].isalnum() or s[j] == "_"):
                    j += 1
            out.append(s[self.i:j])
            self.i = j
        else:
            out.append("$")
            self.i += 1

    def read_backtick(self, w, out):
        w.static = False
        self.unsupported("バッククォート")
        j = self.s.find("`", self.i + 1)
        out.append("`…`")
        self.i = self.n if j < 0 else j + 1

    def skip_balanced(self, pos):
        """pos の位置の ( から、対応する ) の次まで読み飛ばす（中は読まない。閉じなければ末尾まで）"""
        depth, j = 0, pos
        while j < self.n:
            if self.s[j] == "(":
                depth += 1
            elif self.s[j] == ")":
                depth -= 1
                if depth <= 0:
                    j += 1
                    break
            j += 1
        self.i = j


def parse(command):
    """コマンドの文字列を読み取って、(Cmd の並び, 対応しない構文・読み取れなかった形の一覧) を返す"""
    parser = Parser(command)
    items = parser.parse_list()
    return items, parser.problems


def contains_git(text):
    """git の語（前後が英数字・_・- でない git）を含むか"""
    return re.search(r"(^|[^A-Za-z0-9_-])git($|[^A-Za-z0-9_-])", text) is not None


def risky(text):
    """中を読まない形があるときに、止めるか。引用符・\\ を外した文字列に、git の語（- も境目）か、push・commit・reset・clean の語がある、
    または $'…'（エスケープで語を作れる）がある。g''it・$(echo g)it push のように、語を分けた・組み立てた形を通さないため（DEV-313）"""
    return "$'" in text or has_words(text, "git|push|commit|reset|clean")


def has_words(text, words):
    """引用符・\\ を外した文字列に、words（| 区切り）のどれかの語（- も境目）があるか"""
    plain = re.sub(r"\\\n|[\"'\\]", "", text)                  # 行継続（\ と改行）は、語をつなぐ
    return re.search(r"(^|[^A-Za-z0-9_])(%s)($|[^A-Za-z0-9_])" % words, plain) is not None
