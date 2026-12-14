"""Jira 管理のリポジトリで、課題キーの付け忘れを止め、PR 作成後の状態更新を促す hook の本体。

claude-code / codex の2テンプレートに同じ内容で置く（違いは引数の <cli> で吸収する）。
使い方: python3 jira_issue_key.py <cli> <mode>  （標準入力に hook の JSON）
  <cli>  : claude | codex
  <mode> : guard     (PreToolUse)  課題キーの無いブランチ作成・PR 作成を止める
           after-pr  (PostToolUse) gh pr create が成功したら「課題をレビュー中にする」よう知らせる

有効な設定が `tracker: jira` のときだけ働く。まず project/.ai と .ai の tracker.local.md、
次に同じ場所の tracker.md、なければ親からホームまで各 .ai の tracker.local.md → tracker.md（tracker-resolution の
「親ディレクトリの既定」と同じ）。ただし、端末の Jira 無効スイッチ（~/.ai/jira-off）があれば働かない
（Jira に接続しない端末のため。tracker-resolution の「端末の Jira 無効スイッチ」）。
コマンドは区切り（; && || | & 改行）ごとに分け、そのコマンドの引数だけを見る。
引用符の閉じ忘れなどで読み取れないコマンドは止めない（通常の作業を妨げないため）。
"""

import json
import os
import re
import shlex
import subprocess
import sys
from typing import Optional

EXIT_ALLOW = 0
EXIT_BLOCK = 2
SEPARATORS = {";", "&&", "||", "|", "&", ";;", "|&", "(", ")"}
SHELLS = {"sh", "bash", "zsh", "dash"}
GIT_OPTIONS_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
SWITCH_CREATE_OPTIONS = {"-c", "-C", "--create", "--force-create"}
CREATE_BRANCH_OPTIONS = {"-b", "-B"}
# `git branch <名前>` と組み合わせても「作成」のままのオプション。これ以外のオプションがあれば作成ではない
BRANCH_CREATE_OPTIONS = {"-f", "--force", "-t", "--track", "--no-track", "-q", "--quiet", "--recurse-submodules"}
PR_TITLE_OPTIONS = {"-t", "--title"}
PR_URL_PATTERN = re.compile(r"https://github\.com/[^\s\"'\\]+/pull/\d+")
AFTER_PR_MESSAGE = (
    "PR を作成しました{url}。tracker-resolution/jira.md の「作業の始めと終わり」4. に従い、"
    "ブランチ名の課題キーの課題を「レビュー中」に遷移させ、コメントに PR の URL を書いてください。"
)


# ===== 入力の読み取り（CLI ごとの違いを吸収する） =====

def readCommand(cli: str, payload: dict) -> str:
    return payload.get("tool_input", {}).get("command", "")


def projectRoot(cli: str, payload: dict) -> str:
    if cli == "claude" and os.environ.get("CLAUDE_PROJECT_DIR"):
        return os.environ["CLAUDE_PROJECT_DIR"]
    start = payload.get("cwd") or os.getcwd()
    result = subprocess.run(["git", "-C", start, "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    return result.stdout.strip() or start


# ===== tracker.local.md（端末別）→ tracker.md（共有） =====

def trackerCandidates(root: str) -> list:
    """tracker.md を探す順に並べる。親はホームまで（ホームの外にあるプロジェクトは親をたどらない）。"""
    candidates = [
        os.path.join(root, "project", ".ai", "tracker.local.md"),
        os.path.join(root, ".ai", "tracker.local.md"),
        os.path.join(root, "project", ".ai", "tracker.md"),
        os.path.join(root, ".ai", "tracker.md"),
    ]
    home = os.path.realpath(os.path.expanduser("~"))
    current = os.path.realpath(root)
    if os.path.commonpath([home, current]) != home:
        return candidates
    while current != home:
        current = os.path.dirname(current)
        candidates.extend([os.path.join(current, ".ai", "tracker.local.md"),
                           os.path.join(current, ".ai", "tracker.md")])
    return candidates


def isJiraOff() -> bool:
    """この端末で Jira を使わない設定か（~/.ai/jira-off があるか）。"""
    return os.path.isfile(os.path.join(os.path.expanduser("~"), ".ai", "jira-off"))


def validateLocalTracker(candidate: str, text: str) -> None:
    """明示的な端末設定の不備を、正常な非Jira選択と区別する。"""
    required = {"local": (), "github": ("repo",), "jira": ("site", "project"),
                "notion": ("database_url", "data_source_id", "project")}
    values = {}
    for key in ("tracker", "repo", "site", "project", "database_url", "data_source_id"):
        matches = re.findall(r"^" + key + r":[ \t]*(.*)$", text, re.M)
        if len(matches) > 1:
            raise ValueError(f"{candidate}: {key} が重複しています")
        values[key] = matches[0].strip() if matches else ""
    tracker = values["tracker"]
    if tracker not in required:
        raise ValueError(f"{candidate}: tracker が空または不正です")
    if any(not values[key] or values[key].startswith("#") for key in required[tracker]):
        raise ValueError(f"{candidate}: {tracker} の必須項目が不足しています")
    if tracker == "jira" and not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", values["project"]):
        raise ValueError(f"{candidate}: Jiraのprojectが不正です")


def findJiraProject(root: str) -> Optional[str]:
    """最初に見つかった tracker.md が `tracker: jira` なら、`project:` のキーを返す。それ以外と、Jira 無効の端末では None。"""
    if isJiraOff():
        return None
    for candidate in trackerCandidates(root):
        isLocal = candidate.endswith("tracker.local.md")
        if isLocal and os.path.lexists(candidate) and (os.path.islink(candidate) or not os.path.isfile(candidate)):
            raise ValueError(f"{candidate}: 端末別設定は通常ファイルで作成してください")
        if not os.path.isfile(candidate):
            continue
        with open(candidate, encoding="utf-8") as f:
            text = f.read()
        if isLocal:
            validateLocalTracker(candidate, text)
        if not re.search(r"^tracker:\s*jira\s*$", text, re.M):
            return None
        project = re.search(r"^project:\s*([A-Za-z0-9]+)", text, re.M)
        return project.group(1) if project else None
    return None


# ===== コマンドの解析 =====

def splitCommands(command: str) -> list:
    """コマンド文字列を、区切りごとのトークン列に分ける。`sh -c '...'` と `eval '...'` の中身も分ける。"""
    lexer = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=";&|()")
    lexer.whitespace_split = True
    commands, current = [], []
    for token in lexer:
        if token in SEPARATORS:
            commands.append(current)
            current = []
        else:
            current.append(token)
    commands.append(current)
    result = []
    for tokens in commands:
        tokens = dropEnvAssignments(tokens)
        if not tokens:
            continue
        inner = innerScript(tokens)
        if inner is not None:
            result.extend(splitCommands(inner))
        else:
            result.append(tokens)
    return result


def dropEnvAssignments(tokens: list) -> list:
    """先頭の `NAME=value` を外す。"""
    index = 0
    while index < len(tokens) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[index]):
        index += 1
    return tokens[index:]


def innerScript(tokens: list) -> Optional[str]:
    """`sh -c '<中身>'` / `eval '<中身>'` なら中身を返す。"""
    if tokens[0] == "eval" and len(tokens) > 1:
        return " ".join(tokens[1:])
    if os.path.basename(tokens[0]) in SHELLS and "-c" in tokens:
        index = tokens.index("-c")
        if index + 1 < len(tokens):
            return tokens[index + 1]
    return None


def gitSubcommand(tokens: list) -> Optional[tuple]:
    """`git [グローバルオプション] <サブコマンド> <引数...>` なら (サブコマンド, 引数) を返す。"""
    if os.path.basename(tokens[0]) != "git":
        return None
    index = 1
    while index < len(tokens) and tokens[index].startswith("-"):
        index += 2 if tokens[index] in GIT_OPTIONS_WITH_VALUE else 1
    if index >= len(tokens):
        return None
    return tokens[index], tokens[index + 1:]


def optionValue(args: list, names: set) -> Optional[str]:
    """`--name value` / `--name=value` / `-nvalue`（短いオプション）の値を返す。"""
    for index, arg in enumerate(args):
        if arg in names:
            return args[index + 1] if index + 1 < len(args) else None
        for name in names:
            if name.startswith("--") and arg.startswith(name + "="):
                return arg[len(name) + 1:]
            if not name.startswith("--") and arg.startswith(name) and len(arg) > len(name):
                return arg[len(name):]
    return None


def createdBranch(tokens: list) -> Optional[str]:
    """ブランチを作るコマンドなら、作るブランチ名を返す。"""
    parsed = gitSubcommand(tokens)
    if parsed is None:
        return None
    subcommand, args = parsed
    if subcommand == "switch":
        return optionValue(args, SWITCH_CREATE_OPTIONS)
    if subcommand == "checkout":
        return optionValue(args, CREATE_BRANCH_OPTIONS)
    if subcommand == "worktree" and args[:1] == ["add"]:
        return optionValue(args[1:], CREATE_BRANCH_OPTIONS)
    if subcommand == "branch":
        options = [arg for arg in args if arg.startswith("-")]
        names = [arg for arg in args if not arg.startswith("-")]
        isCreate = names and all(option.split("=")[0] in BRANCH_CREATE_OPTIONS for option in options)
        return names[0] if isCreate else None
    return None


def isPrCreate(tokens: list) -> bool:
    return len(tokens) >= 3 and os.path.basename(tokens[0]) == "gh" and tokens[1:3] == ["pr", "create"]


def currentBranch(root: str) -> str:
    result = subprocess.run(["git", "-C", root, "branch", "--show-current"], capture_output=True, text=True)
    return result.stdout.strip()


def hasKey(text: str, project: str) -> bool:
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(project) + r"-[0-9]+", text) is not None


# ===== 各モード =====

def blockReason(commands: list, project: str, root: str) -> Optional[str]:
    """止める理由を返す。止めないなら None。"""
    for tokens in commands:
        branch = createdBranch(tokens)
        if branch is not None and not hasKey(branch, project):
            return f"ブランチ名に Jira の課題キー（{project}-数字）がありません: {branch}"
        if isPrCreate(tokens):
            branchName = currentBranch(root)
            title = optionValue(tokens[3:], PR_TITLE_OPTIONS) or ""
            if not hasKey(branchName, project) and not hasKey(title, project):
                return f"ブランチ名にも PR タイトルにも Jira の課題キー（{project}-数字）がありません: {branchName or '（不明）'}"
    return None


def guard(cli: str, commands: list, project: str, root: str) -> int:
    reason = blockReason(commands, project, root)
    if reason is None:
        return EXIT_ALLOW
    message = (
        f"[jira-issue-key-guard] {reason}\n"
        f"tracker-resolution/jira.md の「作業の始めと終わり」に従い、課題を起票（または既存の課題を特定）して「進行中」にしてから、"
        f"キー（{project}-数字）を含む名前で作り直してください（例: ymizuno-ops/{project}-12-fix-csv）。"
    )
    return deny(cli, message)


def deny(cli: str, message: str) -> int:
    if cli == "claude":
        sys.stderr.write(message + "\n")
        return EXIT_BLOCK
    output = {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": message}}
    print(json.dumps(output, ensure_ascii=False))
    return EXIT_ALLOW


def afterPr(cli: str, commands: list, payload: dict) -> int:
    if not any(isPrCreate(tokens) for tokens in commands):
        return EXIT_ALLOW
    # 失敗した gh pr create（同じブランチの PR がある・認証切れ等）では URL が出ないので、知らせない
    url = PR_URL_PATTERN.search(json.dumps(payload.get("tool_response", ""), ensure_ascii=False))
    if url is None:
        return EXIT_ALLOW
    context = AFTER_PR_MESSAGE.format(url=f"（{url.group(0)}）")
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": context}}, ensure_ascii=False))
    return EXIT_ALLOW


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in ("claude", "codex"):
        sys.stderr.write("[jira_issue_key] 使い方: jira_issue_key.py <claude|codex> <guard|after-pr>\n")
        return EXIT_ALLOW
    cli, mode = sys.argv[1], sys.argv[2]
    payload = json.load(sys.stdin)
    command = readCommand(cli, payload)
    root = projectRoot(cli, payload)
    if not command:
        return EXIT_ALLOW
    try:
        commands = splitCommands(command)
    except ValueError:
        return EXIT_ALLOW
    try:
        project = findJiraProject(root)
    except (OSError, UnicodeError, ValueError) as error:
        message = f"[jira-issue-key-guard] 保存先を確認できません: {error}。端末別設定を修正してください。"
        if mode == "guard" and any(createdBranch(tokens) is not None or isPrCreate(tokens) for tokens in commands):
            return deny(cli, message)
        sys.stderr.write(message + "\n")
        return EXIT_ALLOW
    if project is None:
        return EXIT_ALLOW
    if mode == "guard":
        return guard(cli, commands, project, root)
    if mode == "after-pr":
        return afterPr(cli, commands, payload)
    sys.stderr.write(f"[jira_issue_key] 不明なモード: {mode}\n")
    return EXIT_ALLOW


if __name__ == "__main__":
    sys.exit(main())
