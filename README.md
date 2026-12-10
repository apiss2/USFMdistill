# USFMdistill

USFM（ViT-B/16、BEiT 系 MIM 事前学習の超音波基盤モデル）を任意の CNN に蒸留し、下流タスクで評価する。

- 使い方と振る舞い: [docs/USAGE.md](docs/USAGE.md)
- 学習データの出典: [scripts/download/SOURCES.md](scripts/download/SOURCES.md)

## セットアップ

```
uv sync
uv run pre-commit install
```

## 開発

```
uv run pytest                      # カバレッジ（coverage.lcov も出力）
uv run crap4py src --lcov coverage.lcov
uv run ruff check . && uv run ruff format .
uv run ty check
uv run pre-commit run --all-files
```

コードにコメント・docstring は書かない（`scripts/check_no_comments.py` が pre-commit で検査する。`# noqa` などツール指示と、`__doc__` を CLI help に使うモジュール docstring は許可）。
