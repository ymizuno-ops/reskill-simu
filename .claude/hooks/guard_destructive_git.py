"""guard-destructive.sh の入口が使う、git の呼び出しの読み取りと、止める規則（DEV-312・DEV-313）。

guard_destructive_rules.py（シェルの読み取りの結果をたどる側）が、読み取った git の呼び出し（種類・操作先・オプション・位置引数）を
ここの check に渡す。止める操作: 既定のブランチへの push・push --all など・force push・push / commit --no-verify・
reset --hard・clean・秘密情報らしいファイルのコミット。
4 つのコピー（.claude/hooks・claude-code/.claude/hooks・.codex/hooks・codex/.codex/hooks）で同一にする。
"""
import os
import re
import subprocess

SECRET_RE = re.compile(r"(^|/)\.env(\.[^/]*)?$|\.(pem|key)$|(^|/)secrets\.json$|(^|/)secrets/")
# git のサブコマンドとして読める名前（動的な語のあとに、これ以外の語が来たら、動的な語がサブコマンドかもしれないので止める）
GIT_SUBCOMMANDS = {"add", "am", "apply", "archive", "bisect", "blame", "branch", "bundle", "checkout", "cherry", "cherry-pick",
                   "clean", "clone", "commit", "config", "describe", "diff", "difftool", "fetch", "format-patch", "gc", "grep", "init",
                   "log", "ls-files", "ls-remote", "ls-tree", "merge", "mergetool", "mv", "notes", "pull", "push", "range-diff",
                   "rebase", "reflog", "remote", "reset", "restore", "revert", "rev-list", "rev-parse", "rm", "shortlog", "show",
                   "show-ref", "sparse-checkout", "stash", "status", "submodule", "switch", "tag", "update-index", "version",
                   "whatchanged", "worktree", "read-tree", "help", "maintenance", "var", "hash-object", "cat-file", "symbolic-ref",
                   "for-each-ref", "merge-base", "name-rev", "show-branch", "count-objects", "fsck", "diff-tree", "diff-index",
                   "diff-files", "check-ignore", "check-attr", "verify-commit", "verify-tag"}
BROAD_SUBS = {"add", "mv", "update-index", "apply", "read-tree"}
# git のサブコマンドごとの長いオプション（前方一致で曖昧でなければ git が受理する）と、値を別の語で取るもの
PUSH_LONGS = ("all", "branches", "mirror", "prune", "verbose", "repo", "dry-run", "porcelain", "delete", "tags", "follow-tags",
              "signed", "no-signed", "atomic", "push-option", "receive-pack", "exec", "force-with-lease", "force",
              "force-if-includes", "no-force-with-lease", "no-force-if-includes", "set-upstream", "thin", "no-thin",
              "quiet", "progress", "recurse-submodules", "no-recurse-submodules", "verify", "no-verify", "ipv4", "ipv6")
PUSH_VALUE = ("repo", "receive-pack", "exec", "push-option")
COMMIT_LONGS = ("all", "author", "date", "signoff", "no-signoff", "file", "message", "reuse-message", "reedit-message", "fixup",
                "squash", "reset-author", "template", "edit", "no-edit", "amend", "include", "only", "interactive", "patch",
                "dry-run", "short", "branch", "porcelain", "long", "null", "verbose", "no-verbose", "quiet", "allow-empty",
                "allow-empty-message", "no-verify", "verify", "untracked-files", "status", "no-status", "gpg-sign",
                "no-gpg-sign", "cleanup", "pathspec-from-file", "pathspec-file-nul", "trailer", "post-rewrite", "no-post-rewrite")
COMMIT_VALUE = ("author", "date", "file", "message", "reuse-message", "reedit-message", "fixup", "squash", "template",
                "cleanup", "trailer", "pathspec-from-file")
ADD_LONGS = ("dry-run", "verbose", "force", "interactive", "patch", "edit", "all", "no-all", "ignore-removal", "no-ignore-removal",
             "update", "sparse", "intent-to-add", "refresh", "ignore-errors", "ignore-missing", "renormalize", "chmod",
             "pathspec-from-file", "pathspec-file-nul")
RESET_LONGS = ("soft", "mixed", "hard", "merge", "keep", "quiet", "patch", "no-patch", "recurse-submodules",
               "no-recurse-submodules", "pathspec-from-file", "pathspec-file-nul", "intent-to-add", "refresh", "no-refresh")
CLEAN_LONGS = ("dry-run", "force", "interactive", "quiet", "exclude")


# git への問い合わせが非 0 で終わっても、「無い」だけを意味する場合のエラー文（LC_ALL=C で固定している）。これ以外の失敗は Deny
EXPECTED_ABSENT_RE = re.compile(
    r"^fatal: (not a git repository|cannot change to '.*': No such file or directory"
    r"|ref \S+ is not a symbolic ref|no upstream configured|HEAD does not point to a branch|ambiguous argument 'HEAD'"
    r"|bad revision|bad default revision|unknown revision|Needed a single revision|invalid object name|"
    r"\S+ has no upstream branch|\S+ has no destination|No such ref|No remote configured|'.*' does not point to a branch"
    r"|your current branch '.*' does not have any commits yet)|^error: No such ref|^error: unknown revision", re.M)


class Deny(Exception):
    def __init__(self, message, hint):
        Exception.__init__(self, message)
        self.message = message
        self.hint = hint


def match_long(name, options):
    if name in options:
        return name
    found = [o for o in options if o.startswith(name)]
    return found[0] if len(found) == 1 else None


def parse_opts(args, longs, short_value="", long_value=(), short_attached=""):
    """git のサブコマンドの引数を、(オプションの集合, 位置引数) に読む。長いオプションは前方一致、短いフラグは結合を分ける"""
    flags, pos, rest, i = set(), [], False, 0
    texts = [a.text for a in args]
    while i < len(texts):
        t = texts[i]
        if rest or t == "-" or not t.startswith("-"):
            pos.append(t)
        elif t == "--":
            rest = True
            flags.add("--")
        elif t.startswith("--"):
            name, eq, _value = t[2:].partition("=")
            full = match_long(name, longs)
            positive = match_long(name[3:], longs) if full is None and name.startswith("no-") else None
            if positive:                                    # --no-dry-run など。最後に指定された値で決める
                flags.discard(positive)
                flags.discard({"dry-run": "-n", "force": "-f"}.get(positive, "-"))
            else:
                flags.add(full if full else "?" + name)
            if full in long_value and not eq:
                i += 1
        else:
            for j in range(1, len(t)):
                flags.add("-" + t[j])
                if t[j] in short_attached:
                    break                                           # -S<鍵> など、同じ引数の残りが値
                if t[j] in short_value:
                    if j + 1 >= len(t):
                        i += 1
                    break
        i += 1
    return flags, pos


def read_args(sub, args):
    """止める規則が見るサブコマンドなら (オプション, 位置引数)、見ないものなら None"""
    if sub == "push":
        return parse_opts(args, PUSH_LONGS, "o", PUSH_VALUE)
    if sub == "commit":
        return parse_opts(args, COMMIT_LONGS, "mFCct", COMMIT_VALUE, "Su")
    if sub == "clean":
        return parse_opts(args, CLEAN_LONGS, "e", ("exclude",))
    if sub == "add":
        return parse_opts(args, ADD_LONGS, "", ("chmod", "pathspec-from-file"))
    if sub in ("mv", "update-index", "apply", "read-tree", "checkout", "stash", "reset"):
        return parse_opts(args, RESET_LONGS if sub == "reset" else ())
    return None


def native(path):
    """Windows の Git Bash のパス（/c/Users/...・/tmp/... など）を、ネイティブの git が開ける形にする（Git Bash は git.exe の引数を
    変換するが、Python は変換しない）。変換できないときは、「そんなフォルダは無い」と取り違えて通さず Deny（DEV-367）"""
    if os.name != "nt" or not path.startswith("/") or path.startswith("//"):
        return path
    m = re.match(r"^/([A-Za-z])(/.*)?$", path)
    if m:
        return m.group(1).upper() + ":" + (m.group(2) or "/")
    try:                                                    # /tmp・/home などの割り当ては、Git Bash の cygpath だけが知っている
        out = subprocess.run([os.environ.get("GUARD_DESTRUCTIVE_CYGPATH", ""), "-m", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                             timeout=2, env=dict(os.environ, LC_ALL="C.UTF-8"), check=True)
    except Exception as exc:
        raise Deny("パスを Windows の形に変換できませんでした（%s）。破壊的な git 操作かどうかを確かめられないため止めます。" % exc.__class__.__name__,
                   "C:/... の形のパスを指定して、もう一度実行してください。")
    return out.stdout.decode("utf-8", "replace").rstrip("\r\n")                  # パスの一部の空白は残し、行末の改行だけ取る


class Query:
    """git への問い合わせ。引数は配列で渡し、GIT_* の環境変数を外す。git が非 0 で終わったとき（リポジトリでないなど）は空の結果、
    時間切れ・実行できないときは Deny"""

    def __init__(self):
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env["GIT_OPTIONAL_LOCKS"] = "0"
        self.env["LC_ALL"] = "C"                            # エラーの文面（リポジトリでない、など）を読み分けるため、英語に固定する

    def run(self, directory, *args):
        """結果の文字列。git が「無い」と答えた場合（リポジトリでない・参照が無い・上流が無いなど、予期した不在）だけ空。
        権限エラー・壊れたリポジトリなど、予期しない失敗は、空と取り違えて通さず Deny（DEV-359）"""
        code, out, err = self.run_status(directory, *args)
        if code == 0:
            return out
        if EXPECTED_ABSENT_RE.search(err):
            return ""
        raise Deny("git への問い合わせ（git %s）が失敗しました。破壊的な git 操作かどうかを確かめられないため止めます。" % " ".join(args[:2]),
                   "リポジトリの状態・権限を確かめてから、もう一度実行してください（git の出力は、設定値などを含みうるので、ここには出しません）。")

    def run_status(self, directory, *args):
        """(終了コード, 標準出力, 標準エラー) を返す。時間切れ・実行できないときは Deny"""
        try:
            out = subprocess.run(["git", "-C", native(directory)] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 stdin=subprocess.DEVNULL, timeout=2, env=self.env)
        except Exception as exc:                            # 時間切れ・git が動かない。結果が空なのとは違う（空と取り違えて通さない）
            raise Deny("git への問い合わせが完了しませんでした（%s）。破壊的な git 操作かどうかを確かめられないため止めます。" % exc.__class__.__name__,
                       "もう一度実行してください。時間がかかるリポジトリでは、ユーザーが ! を付けて実行してください。")
        return out.returncode, out.stdout.decode("utf-8", "replace"), out.stderr.decode("utf-8", "replace")

    def protected(self, directory):
        names = ["main", "master"]
        head = self.run(directory, "symbolic-ref", "--short", "refs/remotes/origin/HEAD").strip()
        if "/" in head:
            names.append(head.split("/", 1)[1])
        return names

    def branch(self, directory):
        """今のブランチ名。リポジトリなのに確かめられないとき（壊れた HEAD など）は、空と取り違えて通さず Deny（DEV-359）。
        コミットが無いブランチ（unborn）は、symbolic-ref で名前を読む。リポジトリでないと git が答えた場所だけ空（push 自体が失敗する）。
        権限・所有者の確認などで調べられない場所は、リポジトリでないと決めつけず Deny"""
        code, out, _err = self.run_status(directory, "rev-parse", "--abbrev-ref", "HEAD")
        if code == 0:
            return out.strip()
        code, out, _err = self.run_status(directory, "symbolic-ref", "-q", "--short", "HEAD")
        if code == 0:
            return out.strip()
        code, _out, err = self.run_status(directory, "rev-parse", "--git-dir")
        first = err.strip().split("\n", 1)[0]
        if code != 0 and (first.startswith("fatal: not a git repository")
                          or re.fullmatch(r"fatal: cannot change to '.*': No such file or directory", first)):     # 存在しないフォルダも、push が失敗する場所
            return ""                                       # 権限エラー（Permission denied）などは、リポジトリが無いと決めつけず、下で Deny
        raise Deny("今のブランチを git に問い合わせて確かめられませんでした。既定のブランチへの push かどうかを確かめられないため止めます。",
                   "ブランチ名を指定して push してください: git push -u origin <branch>")

    def push_destination(self, directory):
        """push の行き先のブランチ名。行き先に対応するローカル追跡参照が無いとき（has no local tracking branch）は、エラー文の行き先を使う
        （空として通すと、既定のブランチへの push が通る）。予期した不在（上流が無いなど）だけ空。それ以外の失敗は Deny"""
        args = ("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{push}")
        code, out, err = self.run_status(directory, *args)
        if code == 0:
            out = out.strip()
            return out.split("/", 1)[1] if "/" in out else ""
        m = re.search(r"push destination '(?:refs/heads/)?([^']+)' on remote", err)
        if m:
            return m.group(1)
        if EXPECTED_ABSENT_RE.search(err):
            return ""
        raise Deny("git への問い合わせ（git %s）が失敗しました。破壊的な git 操作かどうかを確かめられないため止めます。" % " ".join(args[:2]),
                   "リポジトリの状態・権限を確かめてから、もう一度実行してください（git の出力は、設定値などを含みうるので、ここには出しません）。")

    def names(self, directory, *args):
        return [n for n in self.run(directory, *args, "-z").split("\0") if n]


def check(invs, query):
    """読み取った git の呼び出し（種類, 操作先の一覧, オプション, 位置引数）の一覧を検査する。止めるときは Deny を投げる"""
    for sub, dirs, flags, pos in invs:
        if sub == "push":
            check_push(query, dirs, flags, pos)
    for sub, dirs, flags, pos in invs:
        if sub == "reset" and "hard" in flags:
            raise Deny("git reset --hard は禁止です（未コミットの変更が失われます）。", "git stash で退避するか、変更を確認してから個別に戻してください。")
    for sub, dirs, flags, pos in invs:
        if sub == "clean" and not ({"dry-run", "-n"} & flags):
            raise Deny("git clean は禁止です（未追跡ファイルが失われます）。", "git clean -n で対象を確認し、必要なら手動で削除してください。")
    for sub, dirs, flags, pos in invs:
        if sub == "commit" and ({"no-verify", "-n"} & flags):
            raise Deny("git commit --no-verify (-n) は禁止です（フックを飛ばします）。", "フックが要求するチェックを先に通してからコミットしてください。")
    check_secrets(invs, query)


def check_push(query, dirs, flags, pos):
    for d in dirs:
        pattern = re.compile(r"(^|[/:+])(%s)([:^~]|$)" % "|".join(re.escape(n) for n in query.protected(d)))
        if any(pattern.search(t) for t in pos):
            raise Deny("既定のブランチ（main/master 等）への push は禁止です。", "ブランチを切って push してください: git switch -c <branch> && git push -u origin <branch>")
    if {"all", "branches", "mirror"} & flags:
        raise Deny("git push --all / --branches / --mirror は禁止です（既定のブランチも push されます）。", "ブランチを指定して push してください: git push -u origin <branch>")
    refspecs = pos[1:]                                                  # 最初の位置引数は、リポジトリ（--repo があっても、位置引数が優先される）
    if (not refspecs and "tags" not in flags) or any(r.lstrip("+") in ("HEAD", "@") or r.lstrip("+").startswith(("HEAD:", "@:")) for r in refspecs):
        # （refspec が無く --tags だけの push は、タグしか送らない。ブランチ・@{push} の行き先は調べない）     # 別ブランチの指定が無い＝カレントを push
        for d in dirs:
            protected = query.protected(d)
            cur = query.branch(d)
            if cur in protected:
                raise Deny("現在 '%s' ブランチにいます。'%s' への直接 push は禁止です。" % (cur, cur), "git switch -c <branch> でブランチを切ってから push してください。")
            if refspecs and not any(r.lstrip("+") in ("HEAD", "@") for r in refspecs):
                continue                                                # HEAD:<ブランチ> のように、すべての refspec が送り先を明示していれば、上で確かめ済み。@{push} は照会しない
            dest = query.push_destination(d)
            if dest in protected:
                raise Deny("このブランチの push の行き先が既定のブランチ（%s）です。" % dest, "行き先を指定して push してください: git push -u origin <branch>")
    if {"force", "-f"} & flags or any(t.startswith("+") for t in (pos if "repo" in flags else refspecs)):
        raise Deny("force push は禁止です。", "巻き戻すなら --force-with-lease を使うか、新しいブランチに push してください。")
    if "no-verify" in flags:
        raise Deny("git push --no-verify は禁止です（pre-push フックを飛ばします）。", "git rebase origin/<既定ブランチ> で取り込んでから push してください。")


def check_secrets(invs, query):
    """秘密情報らしいファイルのコミットを止める。守りの検査なので、読み解かずに、候補を広めに取って一律に止める"""
    if not any(inv[0] == "commit" for inv in invs):
        return
    advice = "秘密情報らしいファイル（.env・*.pem・*.key・secrets.json・secrets/）は add・commit しないでください。本当に必要なら、内容を確認してから手動でコミットしてください。"
    broad, force, dirs = False, False, []
    for sub, d, flags, pos in invs:
        if sub == "commit":
            dirs += [x for x in d if x not in dirs]
            for t in pos:
                if SECRET_RE.search(t):
                    raise Deny("git commit のパス指定に、秘密情報らしいファイルが含まれています: %s" % t, advice)
            broad = broad or bool(pos) or bool({"all", "-a", "only", "-o", "include", "-i", "pathspec-from-file", "--"} & flags)
        elif sub in ("add", "mv", "update-index"):
            for t in pos:
                if SECRET_RE.search(t):
                    raise Deny("git %s の引数に、秘密情報らしいファイルが含まれています: %s" % (sub, t), advice)
            broad, force = True, force or (sub == "add" and bool({"force", "-f"} & flags))
        elif sub in BROAD_SUBS or (sub == "stash" and not (pos[:1] and pos[0] in ("list", "show", "drop", "clear", "create", "store"))) \
                or (sub == "checkout" and "--" in flags):
            broad = True
    for d in dirs:
        top = query.run(d, "rev-parse", "--show-toplevel").strip()
        if not top:
            continue                                                    # リポジトリでない候補（cd の前の作業ディレクトリなど）は、そこではコミットされない
        names = query.names(top, "diff", "--cached", "--name-only")
        if broad:
            names += query.names(top, "diff", "--name-only") + query.names(top, "ls-files", "-o", "--exclude-standard")
            if force:
                names += query.names(top, "ls-files", "-o", "-i", "--exclude-standard")
        hit = next((n for n in names if SECRET_RE.search(n)), None)
        if hit:
            raise Deny("秘密情報らしいファイルがコミット対象に含まれています: %s" % hit, "git restore --staged %s で外すか、本当に必要なら内容を確認してから手動でコミットしてください。" % hit)
