# 使い方と振る舞い

## データ準備

1. `uv run python scripts/download/download.py data [name ...]` — 公開データを `data/raw/<name>/` に取得・展開（ログイン不要）。
2. `uv run python scripts/download/build_pretrain_pool.py data` — `data/pretrain/{images,manifest.csv,stats.json}` を生成（再実行可）。8-bit グレースケール PNG、短辺 256、重複除去済み。
3. 下流データ: `scripts/prepare/fetal_planes.py`（分類。val は train の約 10% を患者単位で分割）と `scripts/prepare/tn3k.py`（セグ。`--fold` で train/val を選択）が `data/downstream/` に整形する。
4. 教師 ckpt の検査: `scripts/download/verify_ckpt.py <ckpt...>`（`weights_only=True` で読めるか確認）。

出典とライセンスは `scripts/download/SOURCES.md`。

## 蒸留

```
uv run python scripts/distill.py student=resnet50 distill_loss=baseline
```

- 引数は Hydra の override 構文（`configs/` が設定の全体）。Python 3.14 で `hydra.main` の CLI が壊れるため compose API を使っている。
- 蒸留に使う画像は、manifest のうち公式 test 分割とベンチマーク重複画像（`benchmark_overlap` 非空）を除いたもの。
- 事前学習済みの生徒は、既定でバックボーン学習率が 0.1 倍になり、最初の 300 step はバックボーンを凍結する（`backbone_lr_mult` / `freeze_backbone_steps` で変更）。
- `distill_loss` の構成: `baseline`（global + dense）/ `relation` / `dinov3`（DINO・iBOT・KoLeo・Gram・multi-crop）/ `tinyusfm`（Domain-Separated MIM・動的重み）/ `full`（全部入り）。
- DINO / iBOT 系の損失はプロトタイプが必要: `scripts/build_prototypes.py [--limit N] [--k-img 4096] [--k-patch 8192] [--out PATH]`。USFM の凍結特徴に対する球面 k-means で作る。
- coreset: `scripts/select_coreset.py --ratio 0.1` が `data/pretrain/manifest_coreset_<N>.csv` を書く。同じ除外条件を適用する。
- 出力は `outputs/distill/<student>/<timestamp>`。Lightning ckpt から生徒の重みだけを取り出すのは `scripts/export_student.py`。

## 評価

- 線形 probe（Fetal Planes）: `scripts/probe.py --student resnet18 --pretrained 0 --student-ckpt out/student.pt`。教師・生徒の初期値・蒸留後を比較する。
- ファインチューニング:
  ```
  uv run python scripts/finetune.py task=cls downstream=fetal_planes backbone=usfm epochs=10
  uv run python scripts/finetune.py task=seg downstream=tn3k backbone=convnext_tiny_dinov3
  ```
  `backbone` は `configs/backbone/` から選ぶ（usfm / tinyusfm / ゼロから / ImageNet / DINOv3 / 蒸留後）。ステージ単位の layer-wise LR decay を使う。
- 指標: 分類は Acc / AUC / macro-F1、セグは Dice / HD95。

## 設計上の前提

- 教師は 224 入力のみ。生徒は任意解像度の入力が可能で、multi-crop の local crop に使う。
- 生徒は timm の `features_only` で stride 4/8/16/32 の 4 ステージを返し、プロジェクタが教師の次元・解像度（768 次元・14×14）に合わせる。
- マスクはブロック単位。生徒には入力側で学習可能なマスクトークンに置き換えて与える。
