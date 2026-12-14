"""guard-destructive.sh が呼ぶ、判定の入口（DEV-312）。

標準入力の JSON（tool_input.command と cwd）を読み、判定して、止めるときだけ 1 行（タブ区切り）で出す。
  deny<TAB><理由><TAB><直し方>
何も出さなければ、通す。シェルの入口（guard-destructive.sh）が、これを CLI ごとの止め方に直す。
同じフォルダの guard_destructive_lex.py・guard_destructive_git.py・guard_destructive_rules.py を、絶対パスで読み込む
（python -I はスクリプトのフォルダを import に使わないので、同じフォルダの json.py などに差し替えられない）。
4 つのコピー（.claude/hooks・claude-code/.claude/hooks・.codex/hooks・codex/.codex/hooks）で同一にする。
"""
import importlib.util
import json
import os
import sys


def load(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def deny(message, hint=""):
    clean = lambda text: " ".join(str(text).split())
    sys.stdout.write("deny\t%s\t%s\n" % (clean(message), clean(hint)))


def main():
    sys.dont_write_bytecode = True
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        command = (data.get("tool_input") or {}).get("command") if isinstance(data, dict) else None
    except Exception:
        return 0                                    # JSON でない・コマンドが無い入力は、判定の対象ではない（今までと同じ）
    if not isinstance(command, str) or not command.strip():
        return 0
    cwd = data.get("cwd") or os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("GUARD_DESTRUCTIVE_PWD") or "."
    try:
        load("guard_destructive_lex")
        load("guard_destructive_git")
        rules = load("guard_destructive_rules")
        rules.evaluate(command, cwd)
    except Exception as exc:                        # 判定できなかったときは、止める（fail-closed）
        if exc.__class__.__name__ == "Deny":
            deny(exc.message, exc.hint)
        else:
            deny("コマンドの解析に失敗しました（%s）。破壊的な git 操作かどうかを確かめられないため止めます。" % exc.__class__.__name__,
                 "もう一度実行するか、ユーザーが ! を付けて実行してください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
