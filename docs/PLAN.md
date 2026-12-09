# USFMdistill 開発計画

USFM（ViT-B/16、BEiT 系の MIM 事前学習）を任意の CNN に蒸留し、超音波の下流タスクに適用する。

## Phase 0 — 骨組み（完了）
- USFM 教師の移植。公開 ckpt（BEiT 事前学習形式）に合わせた構成で、`forward_intermediates` から中間層トークンを取り出す。
- timm の `features_only` を使った生徒の共通インターフェース（stride 4/8/16/32 の 4 ステージ）とレジストリ。DINOv3 ConvNeXt にも対応。
- 生徒の各ステージを教師の次元・解像度（768 次元・14×14）に合わせるプロジェクタとリサイズ処理。

## Phase 1 — ベースライン蒸留（完了・調整中）
- 損失は global（プール後の特徴の cos）と dense（教師ブロック [3,5,7,11] と生徒ステージ 1〜4 の対応、教師側は LayerNorm で正規化、SmoothL1）。relation 損失は任意。
- データはラベルなしの公開超音波画像 61k 枚。公式 test 分割とベンチマーク重複画像を除いた約 40k 枚を蒸留に使う。
- 評価は Fetal Planes の線形 probe（教師・生徒の初期値・蒸留後を比較）。
- 調整中の課題：事前学習済みの生徒（DINOv3）が、短い蒸留で逆に劣化する。対策として次を試す。
  - バックボーンの学習率を下げる
  - プロジェクタだけを先に学習させるウォームアップ
  - global 損失の教師側の値をパッチ平均に変える

## Phase 2 — 下流タスク
- `models/heads/`：分類ヘッド（linear / MLP）と、セグメンテーションのデコーダ（UPerNet は mmseg を使わず自前実装。FPN と U-Net 風デコーダも）。
- `finetune/`：分類用・セグ用の LightningModule と、ステージ単位で学習率を減衰させる layer-wise LR decay。
- データは TinyUSFM と互換の形式（分類はクラスごとのフォルダ、セグは images/labels）。まず手元にある Fetal Planes（分類）と TN3K（セグ）で始める。
- 比較対象は次の 6 つ。
  - USFM
  - TinyUSFM
  - 生徒（ゼロから学習）
  - 生徒（ImageNet で初期化）
  - 生徒（DINOv3 で初期化）
  - 生徒（蒸留後）
- 指標は、分類が Acc / AUC / macro-F1、セグが Dice / HD95。

## Phase 3 — 発展的な蒸留手法

### 3a. TinyUSFM 由来（論文の手法。公式コードには実装がない）
- **Feature–Gradient Driven Coreset Selection**（`data/coreset.py`, `scripts/select_coreset.py`）
  - 教師の特徴空間での多様性と、勾配による情報量を使って蒸留用の画像を選び、データ量に対する効率を高める。
- **Domain-Separated MIM**（`distill/losses/masked.py`, `frequency.py`）
  - マスクした画像を生徒に入力し、マスクしていない画像に対する教師の特徴を予測させる。
  - 損失は空間領域と周波数領域（FFT の振幅・位相）に分けて計算する。
- **Consistency-Driven Dynamic Distillation**（`distill/weighting.py`）
  - 拡張を変えた複数ビューに対する教師出力の一貫性を見て、教師が不安定なサンプルや層の重みを下げる。

### 3b. DINOv2 / DINOv3 由来（DINO loss + iBOT loss とその周辺）
DINOv2/v3 では、画像単位の **DINO loss** とパッチ単位の **iBOT loss** を組み合わせ、さらに KoLeo 正則化を加えている。DINOv3 ではこれに Gram anchoring が加わる。DINOv3 は、大きな ViT からより小さなモデル（ConvNeXt を含む）を蒸留するときにも同系統の損失を使っている（詳細は実装時に論文で確認する）。

ただし USFM は BEiT 系の MIM で学習されたモデルなので、**DINO/iBOT 用のプロトタイプヘッドを持っていない**。そのため次の形に適応させる。

- **プロトタイプの構築**（`distill/prototypes.py`, `scripts/build_prototypes.py`）
  - 蒸留プール全体に対して USFM の特徴を計算し、k-means でプロトタイプ（K ≈ 4096〜8192）を作って固定する。画像単位の特徴（パッチ平均）用と、パッチ単位の特徴用の 2 組を作る。
  - 代替案：教師側にも学習可能なヘッドを付け、生徒の EMA で更新する。ただし教師の表現からずれていくので、優先度は低い。
- **DINO loss**（`distill/losses/dino.py`）
  - 教師側のターゲットは softmax(cos(t, C) / τ_t) とし、centering または Sinkhorn-Knopp で崩壊を防ぐ。
  - 生徒側はプロジェクタ出力を同じプロトタイプに当て、softmax(· / τ_s) との交差エントロピーを取る。
  - **multi-crop**：教師は相対位置バイアスの制約で global crop（224）しか入力できない。生徒の CNN は解像度を問わないので、local crop（例：96）も入力して local → global の対応を学習させる。
- **iBOT loss**（`distill/losses/ibot.py`, `data/masking.py`）
  - 生徒にはブロック単位でマスクした画像を入れ、教師にはマスクなしの画像を入れる。マスクされた位置について、教師のパッチのプロトタイプ分布と、生徒の stride-16 の特徴マップ（14×14 に揃える）から得た予測との交差エントロピーを取る。
  - CNN ではマスクした領域に周辺の情報が畳み込みで漏れ込む。そのため入力側で学習可能なマスクトークンに置き換えるのを基本とし、SparK 風の疎な畳み込みは必要になったら検討する。
  - 3a の Domain-Separated MIM とはマスク生成の部分を共有する。
- **KoLeo 正則化**（`distill/losses/koleo.py`）：生徒の画像単位の埋め込みがバッチ内で一様に散らばるよう促す。
- **Gram anchoring**（`distill/losses/gram.py`）
  - 生徒のパッチ特徴のグラム行列を教師のものに合わせる。今ある `relation.py` を拡張して作る。
  - DINOv3 では、長時間の学習で密な特徴が劣化するのを防ぐ目的で使われている。
- **（比較用）生徒自身の自己蒸留**：生徒の EMA を教師にした純粋な DINO/iBOT の SSL を補助損失として加え、USFM の蒸留と組み合わせたときの効果を確認する。

### 3c. アブレーション計画
同じ生徒と同じ学習ステップ数で、ベースライン（Phase 1）に次の要素を 1 つずつ足して比較する。
- +DINO
- +iBOT
- +KoLeo
- +Gram
- +DS-MIM
- +動的重み
- +coreset

評価には、線形 probe と Phase 2 の下流タスク（分類とセグ）を使う。
