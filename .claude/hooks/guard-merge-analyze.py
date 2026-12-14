# guard-merge.sh から呼ばれる、PreToolUse の入力（標準入力の JSON）を解析する Python（WS-464）。
# 以前は guard-merge.sh の中に `python -c '...'` で埋め込んでいたが、Windows（Git Bash）は引数と環境変数の合計に上限（約 32,000 バイト）があり、
# プログラムが 32,000 バイトを超えて「Argument list too long」で hook が動かなくなったため、別ファイルにした。
# 出力は 1 行 1 件のタブ区切り（cwd / deny / merge）。環境変数 GUARD_WRAPPER・GUARD_WRAPPER_DIR を読む。
# 3 か所（tdd の .claude/hooks・claude-code・codex）で同じ内容にする。
import io, json, os, re, shlex, sys

# 入力と同じく、出力も Python の文字コードの設定によらず UTF-8 にする（WS-427）
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
SHELL_LIKE = SHELLS | {"eval", "source", "."}
SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", ";;", "|&"}
WRAPPERS = {"sudo", "command", "exec", "builtin", "nohup"}
# シェルの予約語。後ろに来るのはコマンドそのものなので、コマンド名の前から読み飛ばす（ラッパーとはみなさない）
RESERVED = {"do", "then", "else", "elif", "if", "while", "until", "{", "!"}
ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
PR_MERGE = re.compile(r"\bpr\s+merge\b", re.I)
# /merge・/merges のあとに英数字・-・. が続くもの（merge-gate.sh などのファイル名）は API のエンドポイントではない
API_MERGE = re.compile(r"/merges?(?![\w.-])|mergePullRequest|enablePullRequestAutoMerge|mergeBranch", re.I)
# コミットステータス・チェックランの作成（POST repos/.../statuses/<sha>・.../check-runs）。CI の結果は scripts/ci-status.sh だけが付ける。
# gh api・curl など、どのクライアントでも、コマンドの文字列にこの宛先があれば止める。
# 読み出し（commits/<sha>/statuses・commits/<sha>/check-runs）は先に取り除いて数えない
CI_READ = re.compile(r"/commits/[^/\s]+/(statuses|check-runs)(?![\w-])")
API_CI_WRITE = re.compile(r"/statuses/[^/?#\s]+|/check-runs(?![\w.-])", re.I)
ALIAS_MERGE = re.compile(r"\balias\b[^;&|\n]*\bmerge\b", re.I)
OUTER_SHELL = re.compile(r"\b(sh|bash|zsh|dash|ksh)\s+(-\w+\s+)*-\w*c\b|\beval\b|\bsource\b")
PIPE_TO_SHELL = re.compile(r"\|\s*(sudo\s+|env\s+)*(\S*/)?(sh|bash|zsh|dash|ksh|xargs|eval|source)\b")
# 引数や標準入力の文字列をプログラムとして実行する言語。プログラムの中から gh を呼べる（subprocess.run(["gh", ...]) など）ため、
# 同じコマンドに gh や GitHub の API の目印があれば止める
INTERPRETER_NAMES = r"python[0-9.]*|node|nodejs|deno|bun|perl|ruby|php|lua|osascript|Rscript|pwsh|powershell"
INTERPRETER = re.compile(r"^(%s)$" % INTERPRETER_NAMES)
PIPE_TO_INTERPRETER = re.compile(r"\|\s*(sudo\s+|env\s+)*(\S*/)?(%s)\b" % INTERPRETER_NAMES)
# プログラムの文字列の中で gh を呼ぶ・GitHub の API を直接叩く目印。フォルダ名や別の名前の一部（gh-sync.py・scripts/gh/x）は
# 数えないが、絶対パスの gh（/usr/bin/gh）や属性（sh.gh(...)）は gh を呼ぶ形なので数える
GH_IN_CODE = re.compile(r"(^|[^\w-])gh([^\w./-]|$)|api\.github\.com")
# 標準入力の内容を引数にしてコマンドを実行するもの。gh に渡す引数が見えない
STDIN_FEEDERS = {"xargs", "parallel"}
MERGE_VALUE_FLAGS = {"-t", "--subject", "-b", "--body", "-F", "--body-file", "-A", "--author-email"}
# 文章の値として扱うフラグ（コマンドごと）。値に $( やバッククォートが無ければ、実行されない文字列として数えない
MESSAGE_FLAGS = {
    ("git", "commit"): {"-m", "--message"},
    ("gh", "pr"): {"-t", "--title", "--subject", "-b", "--body"},
    ("gh", "issue"): {"-t", "--title", "-b", "--body"},
}

def tokenize(s):
    lex = shlex.shlex(s.replace("\n", " ; "), posix=True, punctuation_chars=";&|()")
    lex.whitespace_split = True
    lex.commenters = ""
    return list(lex)

def commands(tokens):
    cur = []
    for t in tokens:
        if t in SEPARATORS:
            if cur: yield cur
            cur = []
        else:
            cur.append(t)
    if cur: yield cur

def command_word(cmd):
    """環境変数の前置き・ラッパーを飛ばした、コマンド名の位置と名前"""
    k = 0
    while k < len(cmd) and (cmd[k] in RESERVED or ASSIGN.match(cmd[k])):
        k += 1
    while k < len(cmd) and (cmd[k] in WRAPPERS or cmd[k] == "env"):
        k += 1
        while k < len(cmd) and (ASSIGN.match(cmd[k]) or cmd[k].startswith("-")):
            k += 1
    if k >= len(cmd):
        return k, ""
    return k, cmd[k].rsplit("/", 1)[-1]

def heredoc_receiver(prefix):
    """ヒアドキュメントの演算子の手前（同じ行）から、本文を受け取るコマンドの名前を返す（分からなければ空）。
    手前に閉じていない引用符があることが多い（--body "$(cat <<EOF など）ため、最後の $( やバッククォート・区切り記号で
    切った残りの先頭の単語で判定する"""
    words = re.split(r"\$\(|`|;|&&|\|\||\||\(", prefix)[-1].split()
    k = 0
    while k < len(words) and ASSIGN.match(words[k]):
        k += 1
    while k < len(words) and (words[k] in WRAPPERS or words[k] == "env"):
        k += 1
        while k < len(words) and (ASSIGN.match(words[k]) or words[k].startswith("-")):
            k += 1
    if k >= len(words):
        return ""
    return words[k].strip("\"\x27").rsplit("/", 1)[-1]

def mask_heredocs(s, res):
    """シェル類以外に渡すヒアドキュメントの本文を空行に置き換える。シェル類に渡す本文はコマンドとして残す。
    インタープリタに渡す本文（python3 - <<EOF・cat <<EOF | node）は、プログラムの文字列として res.code_texts に集める"""
    out, i, n = [], 0, len(s)
    heredoc_re = re.compile(r"<<(-)?\s*([\x27\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
    while i < n:
        m = heredoc_re.match(s, i)
        if not m:
            out.append(s[i]); i += 1; continue
        line_start = s.rfind("\n", 0, i) + 1
        prefix = s[line_start:i]
        out.append(s[i:m.end()]); i = m.end()
        dash, delim = m.group(1), m.group(3)
        nl = s.find("\n", i)
        if nl == -1:
            break
        # 本文がシェルで実行される形なら残して検査する: 受け取るコマンドがシェル類、外側に sh -c / eval / source がある、
        # 同じ行の後ろでシェル類・xargs にパイプで渡している
        receiver = heredoc_receiver(prefix)
        keep = (receiver in SHELL_LIKE
                or OUTER_SHELL.search(prefix) is not None
                or PIPE_TO_SHELL.search(s[i:nl]) is not None)
        is_program = (INTERPRETER.match(receiver) is not None
                      or PIPE_TO_INTERPRETER.search(s[i:nl]) is not None)
        if is_program:
            res.has_interpreter = True
        out.append(s[i:nl + 1]); i = nl + 1
        while i < n:
            end = s.find("\n", i)
            line = s[i:end] if end != -1 else s[i:]
            check = line.lstrip("\t") if dash else line
            i = end + 1 if end != -1 else n
            if check == delim:
                out.append(line + "\n"); break
            if is_program:
                res.code_texts.append(line)
            out.append((line if keep else "") + "\n")
    return "".join(out)

class Result:
    def __init__(self):
        self.merges = []      # (target, match_head)
        self.denies = []
        self.texts = []       # 照合に使う、コマンドごとの引用符を外したトークン（文章の値・再帰で調べた本体は除く）
        self.code_texts = []  # プログラムの文字列になりうるもの: gh 以外のコマンドのトークンと、インタープリタに渡すヒアドキュメントの本文
        self.has_interpreter = False
        self.cd = False
        self.has_gh = False        # gh を呼ぶコマンドがある
        self.path_reset = False    # PATH を上書き・取り消す形がある（gh のラッパーを迂回できる）

# gh のラッパー（../bin/gh）がある環境では、ラッパーを迂回する形を止める: 本物の gh の絶対パス、PATH の上書き・取り消し、
# デフォルトの PATH で探す形（command -p・env -i）。$PATH を残したままの追加（PATH=$PATH:/x）は迂回にならないので通す
WRAPPER = os.environ.get("GUARD_WRAPPER") == "1"
WRAPPER_DIR = os.environ.get("GUARD_WRAPPER_DIR", "")
PATH_ASSIGN = re.compile(r"^PATH\+?=(.*)$", re.S)
PATH_RESET_FLAGS = {"-i", "--ignore-environment", "-p", "-P"}
PATH_APPEND = re.compile(r"^(\$PATH|\$\{PATH\})(:|$)")
PATH_BYPASS_MSG = "gh のラッパー（bin/gh）を迂回できる形は、マージの関門を通らないため禁止です。gh は PATH 上の名前（gh）で呼び、PATH は上書きしないでください。"
ENV_FILE_MSG = "CLAUDE_ENV_FILE に書くと、以降のすべての Bash コマンドの環境が変わり、gh のラッパーを外せるため禁止です。"

def path_reset(cmd, k, name):
    """コマンド先頭の代入・ラッパーのオプション（export の引数を含む）に、PATH を落とす形があるか"""
    if name in ("unset", "printf", "read", "mapfile", "readarray") and "PATH" in cmd[k + 1:]:
        return True
    toks = cmd[:k] + (cmd[k + 1:] if name in ("export", "declare", "local", "readonly", "typeset") else [])
    for t in toks:
        m = PATH_ASSIGN.match(t)
        # 通すのは、$PATH のあとに足す形（PATH=$PATH:/x）だけ。前に足す形や、PATH を削る・書き換える形（${PATH#*:}・$PATHX）は止める
        # wrap-path.sh が足す PATH=<ラッパーの場所>:$PATH（ラッパーの場所は、この hook の隣の bin の実体のパスと完全に一致するものだけ）は、迂回にならない
        if m and WRAPPER_DIR and m.group(1) == WRAPPER_DIR + ":$PATH":
            continue
        if m and not PATH_APPEND.match(m.group(1)):
            return True
    # env -u PATH だけを数える（env -u GH_TOKEN は PATH を落とさない）。-u の値は command_word に名前の位置と見なされるので、k までを見る
    # -u を複数並べる（env -u GH_TOKEN -u PATH gh）・値を直結する（-uPATH）書き方があるので、env があれば、コマンドの全体から -u の値を見る
    if "env" in cmd[:k + 1]:
        for i, t in enumerate(cmd):
            if t in ("--unset=PATH", "-uPATH") or (t in ("-u", "--unset") and i + 1 < len(cmd) and cmd[i + 1] == "PATH"):
                return True
    return any(t in PATH_RESET_FLAGS for t in cmd[:k])

# 本物の gh のパスを別の名前に固定できるコマンド（hash -p・ln・cp など）と、gh の手前に付くコマンド。パスの gh が引数にあれば止める。
# ラッパー自身のパス（.claude・.codex・.agents の bin/gh）は迂回にならないので数えない
PATH_PINNERS = {"hash", "ln", "cp", "install", "mv", "alias", "time", "timeout", "nice", "stdbuf", "xargs"}

def real_gh_path(t):
    return "/" in t and t.rsplit("/", 1)[-1] == "gh" and not t.endswith((".claude/bin/gh", ".codex/bin/gh", ".agents/bin/gh"))

def repo_flag(t):
    """別のリポジトリを指すフラグか（-R o/r・-Ro/r・-R=o/r・--repo o/r・--repo=o/r）"""
    return t in ("-R", "--repo") or t.startswith("--repo=") or (t.startswith("-R") and not t.startswith("--"))

def repo_flag_width(t):
    """フラグ自身と、値が別の語なら値の分の語数"""
    return 2 if t in ("-R", "--repo") else 1

def gh_command(args, res, in_subst):
    rest = list(args)
    while rest and rest[0].startswith("-"):
        flag = rest.pop(0)
        if repo_flag(flag):
            res.denies.append("別のリポジトリ（-R / --repo）を指す gh のコマンドで、PR のマージは確かめられません。")
            if repo_flag_width(flag) == 2 and rest:
                rest.pop(0)
    # サブコマンドが変数・コマンド置換・ブレース展開・ワイルドカード（gh $p merge・gh pr `echo merge`・gh pr mer{ge,}）だと、
    # シェルが展開した後に何になるかを確かめられないので止める（本物のサブコマンドは英字だけ）
    if rest and (dynamic(rest[0]) or (rest[0] == "pr" and len(rest) > 1 and dynamic(rest[1]))):
        res.denies.append("gh のサブコマンドに、シェルが展開する文字（$ ` * ? [ { ~）があるため、PR のマージかどうかを確かめられません。サブコマンドはそのまま書いてください。")
        return
    if rest[:2] == ["auth", "token"]:
        res.denies.append("gh auth token でトークンを取り出す形は、gh の外から API を呼べて関門を迂回できるため禁止です。")
        return
    if rest and rest[0] == "api":
        api_endpoint_check(rest[1:], res)
        return
    # pr とサブコマンドの間にはフラグを置ける（gh pr -R o/r merge 7）。フラグを読み飛ばして、サブコマンドを見る
    if rest and rest[0] == "pr":
        j, found_repo_flag = 1, False
        while j < len(rest) and rest[j].startswith("-"):
            if repo_flag(rest[j]):
                found_repo_flag = True
                j += repo_flag_width(rest[j])
            else:
                j += 1
        rest = ["pr"] + rest[j:]
        # フラグを読み飛ばしたあとのサブコマンドが動的（gh pr -R o/r $X 7）でも、何になるかを確かめられない
        if len(rest) > 1 and dynamic(rest[1]):
            res.denies.append("gh のサブコマンドに、シェルが展開する文字（$ ` * ? [ { ~）があるため、PR のマージかどうかを確かめられません。サブコマンドはそのまま書いてください。")
            return
        if found_repo_flag and rest[:2] == ["pr", "merge"]:
            res.denies.append("別のリポジトリ（-R / --repo）を指す gh のコマンドで、PR のマージは確かめられません。")
    if rest[:2] != ["pr", "merge"]:
        return
    if in_subst:
        res.denies.append("コマンド置換（$(...)・バッククォート）の中のマージは、関門で確かめられません。gh pr merge <番号> を単独のコマンドとして実行してください。")
        return
    target, match_head = "-", ""
    tail = rest[2:]
    j = 0
    while j < len(tail):
        t = tail[j]
        if repo_flag(t):
            res.denies.append("別のリポジトリ（-R / --repo）の PR のマージは、このリポジトリの関門で確かめられません。")
            j += repo_flag_width(t)
            continue
        if t == "--match-head-commit":
            match_head = tail[j + 1] if j + 1 < len(tail) else ""
            j += 2; continue
        if t.startswith("--match-head-commit="):
            match_head = t.split("=", 1)[1]
            j += 1; continue
        if t in MERGE_VALUE_FLAGS:
            j += 2; continue
        if t.startswith("-"):
            j += 1; continue
        if target == "-":
            target = t
        j += 1
    res.merges.append((target, match_head))

# シェルが展開する文字。これを含む単語は、展開した後に何になるかを確かめられない
DYNAMIC_CHARS = set("$`*?[{~")
# gh api の宛先で、gh 自身が置き換える目印（シェルは展開しない）
API_PLACEHOLDERS = ("{owner}", "{repo}", "{branch}")
API_VALUE_FLAGS = {"-X", "--method", "-H", "--header", "-f", "--raw-field", "-F", "--field", "--input",
                   "-q", "--jq", "-t", "--template", "--hostname", "-p", "--preview", "--cache"}
API_QUERY = re.compile(r"[A-Za-z0-9_.%-]+=[A-Za-z0-9_.%,:+-]*(&[A-Za-z0-9_.%-]+=[A-Za-z0-9_.%,:+-]*)*")

def dynamic(word):
    return any(c in DYNAMIC_CHARS for c in word)

# コマンド名を変数・コマンド置換・glob で作る形（G=gh; $G pr merge 7）は、何を実行するか分からない。
# 動的な語のあとの、最初の2つの（フラグでない）引数に、gh のマージに使うサブコマンドの語があれば止める。
# 前置き（time・nice・timeout・sudo -u root など）の種類に左右されないよう、コマンド名の位置ではなくコマンド全体で見る
NAME_BUILT_GH_ARGS = {"pr", "merge", "api", "alias"}
NAME_BUILT_CHARS = set("$`*?[{")
SUBST_BODY = re.compile(r"\$\([^()]*\)|`[^`]*`")
NAME_BUILT_MSG = "コマンド名を変数・コマンド置換で作る形は、gh pr merge かどうかを確かめられません。コマンド名はそのまま書いてください。"

def substitutions_flat(s):
    """$(...)・バッククォートの本文のうち、括弧を含まないもの（内側の置換）"""
    return [m.group(0)[2:-1] if m.group(0).startswith("$(") else m.group(0)[1:-1] for m in SUBST_BODY.finditer(s)]

# gh / git を変数に代入する形（G=gh; $G $A $B 7）は、コマンド名と引数の語が見えないため、マージかどうかを確かめられない。
# 代入の値が語として gh / git に一致するもの（X=gh・X="git"・X=/usr/bin/gh・export X=gh）と、
# 代入する $(...) の中で gh / git がコマンド名以外の位置にあるもの（X=$(echo gh)）を止める。
# X=$(git rev-parse HEAD) のように gh / git を実行する置換と、ghost のような別の語は通す
# 代入の値として止める語。ここに足すと、その名前の代入も止まる
GH_NAMES = {"gh", "git"}
ASSIGN_DECLS = {"export", "declare", "local", "readonly", "typeset"}
# $(...) の直前が「名前=」（引用符つきも可）の形か、を見る正規表現。代入の値として置換を使っているかの判定に使う
ASSIGN_VALUE_PREFIX = re.compile(r"(?:^|[\s;&|(])[A-Za-z_][A-Za-z0-9_]*\+?=[^;&|]*$")
ASSIGN_ANY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\+?=")
DEFAULT_VALUE = re.compile(r"\$\{[^}]*?:?[-=+?]([^}]*)\}")
GH_ASSIGN_MSG = "gh や git を変数に代入する形は、gh pr merge かどうかを確かめられません。gh はそのまま書いてください。"

def assigned_gh(cmd):
    """コマンド先頭の代入（と export など宣言の引数）のうち、値が gh / git に一致するものがあるか"""
    k, name = command_word(cmd)
    # X+=gh は command_word が代入と見なさずコマンド名の位置に残すため、その語も数える
    words = cmd[:k + 1] if k < len(cmd) and ASSIGN_ANY.match(cmd[k]) else cmd[:k]
    if name in ASSIGN_DECLS:
        words = words + cmd[k + 1:]
    return any(ASSIGN_ANY.match(t) and gh_value(t.split("=", 1)[1]) for t in words)

def gh_value(value):
    """代入の値、または ${Y:-gh} の既定値が gh / git か（ドル引用符 $ で始まる値の先頭の $ は外す）"""
    return any(v.lstrip("$").rsplit("/", 1)[-1] in GH_NAMES for v in [value] + DEFAULT_VALUE.findall(value))

def body_names_gh(body):
    """置換の本文に、コマンド名以外の位置で gh / git の語があるか（echo gh）。gh / git を実行する形（git rev-parse）は数えない"""
    try:
        tokens = tokenize(body)
    except ValueError:
        tokens = body.split()
    for cmd in commands(tokens):
        # command -v gh は gh を実行せず場所を返すだけなので、gh をコマンド名とは数えない
        k = -1 if cmd[:2] in (["command", "-v"], ["command", "-V"]) else command_word(cmd)[0]
        if any(t.rsplit("/", 1)[-1] in GH_NAMES for i, t in enumerate(cmd) if i != k):
            return True
    return False

def name_built_check(s, res, depth=0):
    # $(...) とバッククォートは、トークンに分けると中身が別のコマンドに割れるため、先に1語（$S）にまとめてから見る（内側から5段）
    # 置き換える前の本文も見る（x=$($G pr $c 1) のように、置換の中のコマンドも対象）
    flat = s
    for _ in range(5):
        for m in SUBST_BODY.finditer(flat):
            body = m.group(0)[2:-1] if m.group(0).startswith("$(") else m.group(0)[1:-1]
            if depth < 5:
                name_built_check(body, res, depth + 1)
            if ASSIGN_VALUE_PREFIX.search(flat[:m.start()]) and body_names_gh(body):
                res.denies.append(GH_ASSIGN_MSG)
                return
        flat, n = SUBST_BODY.subn("$S", flat)
        if not n:
            break
    # 括弧を含む本文などで1語にまとまらなかった置換が残るとき（$( やバッククォートが残る・閉じ括弧が余る・引用符が閉じない）は、
    # 解析できないとみなし、同じコマンドにある語だけで判定する
    unparsed = "$(" in flat or "`" in flat or flat.count(")") > flat.count("(")
    try:
        tokens = tokenize(flat)
    except ValueError:
        tokens = flat.split()
        unparsed = True
    for cmd in commands(tokens):
        if assigned_gh(cmd):
            res.denies.append(GH_ASSIGN_MSG)
            return
        # コマンド名を変数・置換で作る形は、gh かもしれないものとして数える（PATH を落とす形と一緒にあれば止めるため）
        k0 = command_word(cmd)[0]
        if k0 < len(cmd) and cmd[k0] not in RESERVED and any(c in NAME_BUILT_CHARS for c in cmd[k0]):
            res.has_gh = True
        if command_word(cmd)[1] in ("gh", "git"):
            continue
        if unparsed and any(t.lower() in NAME_BUILT_GH_ARGS for t in cmd):
            res.denies.append(NAME_BUILT_MSG)
            return
        # 動的な語のすべてを起点にする（空の変数などで pr を最初の2語の外へ押し出す形を止める）
        words = [t for t in cmd if not t.startswith("-")]
        for p, t in enumerate(words):
            if t in RESERVED or ASSIGN.match(t) or not any(c in NAME_BUILT_CHARS for c in t):
                continue
            if any(w.lower() in NAME_BUILT_GH_ARGS for w in words[p + 1:p + 3]):
                res.denies.append(NAME_BUILT_MSG)
                return

def api_endpoint_check(args, res):
    """gh api の位置引数（宛先）を、許す形以外は止める。宛先が動的だと、マージの API（/merge・/merges）かどうかを
    確かめられないため。フラグの読み方がずれても安全な側に倒れるよう、最初の1つではなく位置引数のすべてを確かめる
    （-iX PUT のようにまとめた1文字のフラグで、値が位置引数に見えても止まる）。
    許す形: gh の目印（{owner}・{repo}・{branch}）を除いてシェルが展開する文字を含まない。? の後ろは「キー=値」の問い合わせだけ。
    graphql は宛先が固定なので見ない（GraphQL の問い合わせの中の $id などは変数の宣言で、宛先ではない）"""
    positional, j = [], 0
    while j < len(args):
        t = args[j]
        if t in API_VALUE_FLAGS:
            j += 2
            continue
        if t.startswith("-"):
            j += 1
            continue
        positional.append(t)
        j += 1
    if positional[:1] == ["graphql"]:
        return
    for word in positional:
        path, sep, query = word.partition("?")
        for mark in API_PLACEHOLDERS:
            path = path.replace(mark, "")
        if dynamic(path) or (sep and not API_QUERY.fullmatch(query)):
            res.denies.append("gh api の宛先に、シェルが展開する文字（$ ` * ? [ { ~）があるため、マージの API かどうかを確かめられません。宛先はそのまま書いてください（今のリポジトリは {owner}/{repo} の目印、一覧は --paginate で取れます）。")
            return

def embeds_command(value):
    return "$(" in value or "`" in value

def inert_indices(name, args):
    """文章の値（git commit -m など）のうち、コマンドを埋め込んでいないトークンの位置（args の添字）"""
    flags = MESSAGE_FLAGS.get((name, args[0])) if args else None
    if not flags:
        return set()
    found = set()
    for j, t in enumerate(args):
        if t in flags and j + 1 < len(args):
            if not embeds_command(args[j + 1]):
                found.add(j + 1)
        elif any(f.startswith("--") and t.startswith(f + "=") for f in flags):
            if not embeds_command(t.split("=", 1)[1]):
                found.add(j)
    return found

def substitutions(word):
    """トークンの中のコマンド置換（$(...)・バッククォート）の本体。閉じていなければ末尾までを本体とする"""
    bodies, i, n = [], 0, len(word)
    while i < n:
        if word.startswith("$(", i):
            level, j = 1, i + 2
            while j < n and level:
                if word[j] == "(":
                    level += 1
                elif word[j] == ")":
                    level -= 1
                j += 1
            bodies.append(word[i + 2:j - 1] if level == 0 else word[i + 2:])
            i = j
        elif word[i] == "`":
            j = word.find("`", i + 1)
            bodies.append(word[i + 1:] if j == -1 else word[i + 1:j])
            i = n if j == -1 else j + 1
        else:
            i += 1
    return bodies

def scan(s, res, depth=0, in_subst=False):
    if depth > 5:
        res.denies.append("入れ子が深すぎて、PR のマージかどうかを確かめられません。")
        return
    name_built_check(s, res)
    try:
        tokens = tokenize(s)
    except ValueError:
        # 引用符が閉じていないなど解析できない文字列は、そのまま照合する（確かめられない側で止めるため）
        res.texts.append(s)
        return
    for cmd in commands(tokens):
        k, name = command_word(cmd)
        if WRAPPER and path_reset(cmd, k, name):
            res.path_reset = True
        if not name:
            continue
        if WRAPPER and ((name == "gh" and real_gh_path(cmd[k]))
                        or (name in PATH_PINNERS and any(real_gh_path(t) for t in cmd[k + 1:]))):
            res.denies.append(PATH_BYPASS_MSG)
        args = cmd[k + 1:]
        skip = inert_indices(name, args)
        if name in ("cd", "pushd", "popd"):
            res.cd = True
        if name in SHELLS:
            for m, a in enumerate(args):
                if a == "-c" or (a.startswith("-") and not a.startswith("--") and "c" in a):
                    if m + 1 < len(args):
                        skip.add(m + 1)
                        scan(args[m + 1], res, depth + 1, in_subst)
                    break
        elif name == "eval":
            skip.update(range(len(args)))
            scan(" ".join(args), res, depth + 1, in_subst)
        elif name == "gh":
            gh_command(args, res, in_subst)
        words = cmd[:k + 1] + [a for j, a in enumerate(args) if j not in skip]
        # インタープリタは、コマンド名の位置だけでなく、ラッパーの後ろ（timeout 30 python3・uv run python・xargs node）も数える
        if any(INTERPRETER.match(w.rsplit("/", 1)[-1]) for w in words):
            res.has_interpreter = True
        for w in words:
            for body in substitutions(w):
                scan(body, res, depth + 1, True)
        gh_at = next((i for i, w in enumerate(words) if i > k and w.rsplit("/", 1)[-1] == "gh"), None)
        if name == "gh" or gh_at is not None:
            res.has_gh = True
        if name in STDIN_FEEDERS and gh_at is not None:
            res.denies.append("%s から gh を呼ぶ形は、引数が標準入力から来て何を実行するか見えないため、関門で確かめられません。gh を単独のコマンドとして実行してください。" % name)
        elif (name != "gh" and gh_at is not None
                and (PR_MERGE.search(" ".join(words)) or API_MERGE.search(" ".join(words))
                     or any(dynamic(w) for w in words[gh_at + 1:]))):
            res.denies.append("gh の前に解析できないラッパー（%s など）があるマージは、関門で確かめられません。gh pr merge <番号> を単独のコマンドとして実行してください。" % name)
        res.texts.append(" ".join(words))
        if name != "gh":
            res.code_texts.append(" ".join(words))

# 入力を読めないときは、確かめられないものとして止める（WS-427）
try:
    data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("入力が JSON のオブジェクトではない")
except Exception:
    print("deny\thook の入力を JSON として読めないため、PR のマージかどうかを確かめられません。もう一度実行してください。続くときはユーザーに伝えてください。")
    sys.exit(0)
# Claude Code・Codex: tool_input.command と cwd。
command = data.get("tool_input", {}).get("command", "") or ""
cwd = data.get("cwd") or ""

res = Result()
masked = mask_heredocs(command, res)
scan(masked, res)
if res.path_reset and res.has_gh:
    res.denies.append(PATH_BYPASS_MSG)

# 実行されない文章の値を除いた、引用符を外したトークンで、マージに見える文字列を数える
rest = "\n".join(res.texts)
if WRAPPER and "CLAUDE_ENV_FILE" in rest:
    res.denies.append(ENV_FILE_MSG)

# インタープリタが同じコマンドにあり、プログラムになりうる文字列に gh や GitHub の API の目印があれば、
# プログラムの中から何を実行するかは確かめられないので止める（gh 自身のコマンド python3 x.py && gh pr view 7 は数えない）
if res.has_interpreter and any(GH_IN_CODE.search(t) for t in res.code_texts):
    res.denies.append("インタープリタ（python -c・node -e・標準入力のプログラムなど）の中から gh や GitHub の API を呼ぶ形は、関門で確かめられません。gh はシェルのコマンドとして直接実行してください。")

if API_MERGE.search(rest):
    res.denies.append("API でのマージ（/merge・/merges・mergePullRequest・enablePullRequestAutoMerge・mergeBranch）は、マージの関門を通らないため禁止です。gh pr merge <番号> を使ってください。")
if API_CI_WRITE.search(CI_READ.sub("", rest)):
    res.denies.append("コミットステータス・チェックランの作成（statuses/<sha>・check-runs）は、CI の結果の偽装になるため禁止です。テストの結果は scripts/ci-status.sh が付けます。")
if ALIAS_MERGE.search(rest):
    res.denies.append("gh alias でマージを言い換える設定は、マージの関門を迂回できるため禁止です。")
if len(PR_MERGE.findall(rest)) > len(res.merges):
    res.denies.append("解析しきれない形（$(...)・バッククォート・timeout や xargs の後ろ・シェルに渡すヒアドキュメントなど）に「pr merge」があり、PR のマージかどうかを確かめられません。gh pr merge <番号> を単独のコマンドとして実行してください。")
if res.merges:
    if res.cd:
        res.denies.append("同じコマンドの中で cd / pushd してからのマージは、関門と実際のマージで対象のリポジトリがずれるため禁止です。マージは単独のコマンドとして実行してください。")
    if re.search(r"\bGH_(REPO|HOST)\b", rest):
        res.denies.append("GH_REPO / GH_HOST を指定したマージは、関門と実際のマージで対象のリポジトリがずれるため禁止です。")

# UTF-8 で表せない場所は、置き換えると別のフォルダを指すので、分からないものとして扱う（マージは場所が分からないとして止まる）
try:
    cwd.encode("utf-8")
except UnicodeEncodeError:
    cwd = ""
print("cwd\t" + cwd.replace("\t", " ").replace("\n", " "))
for reason in res.denies:
    print("deny\t" + reason)
for target, match_head in res.merges:
    print("merge\t%s\t%s" % (target.replace("\t", " "), match_head.replace("\t", " ")))
