# Claude Code Settings

@AGENTS.md
@CLAUDE.local.md
<!-- 共通の指示は AGENTS.md（Codex と共通。WS-398）。このファイルには Claude Code 固有の部分だけを書く。 -->

---

## Claude Code 固有設定

- **スキルパス**: `~/.claude/skills/`（`tdd/skills/install.sh` が `tdd/skills/` からスキル単位でリンクする）。スキルの一覧とトリガーの例は `~/.claude/skills/guide/skills-index.md`
- **preferred_model_main**: `opusplan`（`.claude/settings.json` の `"model"`。plan mode の間はその時点の最新の Opus、それ以外は最新の Sonnet で動く。要件定義・実装計画は Opus、実装は Sonnet にしてトークンを節約するため（DEV-309）。人が `/model` で選んだモデルが優先される）
- **preferred_model_sub**: `sonnet`（サブエージェント・定型作業用。別名で、その時点の最新の Sonnet を指す）
- **Fable は指定しない**: サブエージェントにもスキルの手順にも `model: "fable"` を指定しない。Fable を使うかは人が判断する。`.claude/hooks/guard-model.sh` が、Agent・Workflow で Fable を指定する呼び出しを止める
- **plan mode の操作（AGENTS.md の「計画は plan mode で」の Claude Code での操作）**: Shift+Tab で入る（`opusplan` は plan mode の外では Sonnet のため、勧める意味がある）。plan mode でも、Claude Code が計画を書かせる専用のファイル（plan mode の指示が示すもの。承認に出すのに要る）は書いてよい。OFF でもモデルの設定（`opusplan`）は変わらないので、常に同じモデルを使うなら人が `/model` で選ぶ。出典: Claude Code の公式ドキュメント（model-config。2026-12-08 確認）
- **大きなファイルは範囲を指定して読む**: 350 行を超えるテキストのファイルを、範囲を指定せずに Read しない（トークンの節約）。先に Grep で行番号を探し、`offset`・`limit` で必要な部分だけを読む。全体が要るときは `limit` に行数を書く。`.claude/hooks/guard-large-read.sh` が、24KB（おおよそ 350 行）を超えるファイルの範囲の無い読み込みを止める（ファイルを開かずに大きさだけで判定し、`.env` など既定の拒否に当たりうるファイルと、途中にリンクのあるパスは通す。Windows では判定しない。閾値は環境変数 `AI_READ_MAX_KB`。0 で止めない）
- **英語の応答は日本語で書き直させる**: AGENTS.md の「出力言語」を機械的に守らせる。`.claude/hooks/guard-japanese.sh`（Stop hook）が、最後の応答に日本語が 1 文字も無く、英単語が 8 語以上あるとき（コード・URL も数える）、日本語で書き直すよう知らせて止める。日本語を含む応答と短い応答は止めない。止めた直後の再実行（`stop_hook_active`）では止めない（無効にするには環境変数 `AI_JAPANESE_GUARD=0`。対象にする英単語数は `AI_JAPANESE_MIN_WORDS`、既定 8）
- **会話の長さ（AGENTS.md の「トークン節約」の Claude Code での操作）**: `/clear`・`/rewind`・`/compact` は人が打つ操作なので、AI は当てはまるときに人に勧める。タスクが変わったら `/clear`（プロジェクトの指示は残る）。うまくいかなかったやり方は `/rewind`（入力欄が空のときに Esc を 2 回）で試す前まで戻し、分かったことを添えて指示し直す。`/rewind` を勧める前に、Bash だけで変えたファイル（`/rewind` では戻らない）があれば、AI がそのファイルと、AI が変えた部分だけを戻す方法を人に示し、確かめてもらってから戻す（会話を戻すと AI の編集の履歴が消え、AI の変更と人の変更を見分けられなくなるため。同じファイルやほかのファイルにある人の未コミットの変更は残す。ファイルごと元に戻す操作は、人の変更が無いと確かめたときだけ）。そのうえで勧めるのは会話だけを戻す操作を基本にし、コードも戻すときは、戻る差分（同じファイルへの人の未コミットの変更を含むか）を人が確かめてからにする。長くなったら、余裕のあるうちに `/compact <残す話題>` で方向を添えて要約する（会話の中だけで伝えた指示は要約で消えうるので、続けて守る決まりはファイルに書く）。結論だけが要る調査は、AI がサブエージェントに任せる（親の会話には結果だけが戻る）。出典: Claude Code の公式ドキュメント（commands・checkpointing・context-window・sub-agents。2026-11-24 確認）

### Subagents（サブエージェント）
`.claude/agents/` 定義済みエージェント。「〜を並列で」「〜を分担して」と依頼すると発動:

| エージェント | 用途 |
|------------|------|
| `sub-review` | コードレビュー専用 |
| `sub-test` | テスト生成専用 |
| `sub-architect` | 設計・アーキテクチャ検討専用 |

