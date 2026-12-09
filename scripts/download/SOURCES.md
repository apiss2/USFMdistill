# Data sources for the unlabeled ultrasound pool (data/pretrain)

Everything here is downloaded **without login** by `scripts/download/download.py` (registry: `sources.py`), then
`scripts/download/build_pretrain_pool.py` writes `data/pretrain/{images,manifest.csv,stats.json}`.
Re-run: `uv run --no-project --with requests,gdown,tqdm python -I scripts/download/download.py data [names]` then
`uv run --no-project --with pillow,numpy,opencv-python-headless,tqdm python -I scripts/download/build_pretrain_pool.py data`.
Raw extractions live in `data/raw/<name>/` (labels/masks kept); archives in `data/downloads/` (can be deleted).

Manifest columns: `path, source, orig_path, orig_split, width, height, benchmark_overlap`.
Images are 8-bit grayscale PNG, shorter side = 256. Exact duplicates (file SHA-1; decoded-frame SHA-1 for video) removed
across all sources (first source in processing order wins). `orig_split` = `unknown` where the dataset has no official split.

## Sources in the pool (61,040 images)

| source | what | URL | license | taken | official split in manifest? |
|---|---|---|---|---|---|
| fetal_planes | Fetal Planes DB | zenodo 3904280 | CC BY 4.0 | 11,921 | yes: train 6,874 / test 5,047 (CSV `Train` column) |
| aul | AUL liver | zenodo 7272660 | CC BY 4.0 | 735 | no |
| busbra | BUS-BRA breast | zenodo 8231412 | CC BY 4.0 | 1,875 | no (5/10-fold CSVs in raw) |
| psfhs | PSFHS pubic symphysis/fetal head (FH-PS-AoP family; the zenodo id in the TinyUSFM readme, 10902237, is an unrelated record) | zenodo 10969427 | CC BY 4.0 | 1,352 | no |
| tn3k | TN3K thyroid | Google Drive (TRFE-Net repo) | not stated | 3,493 | yes: train 2,879 (incl. val folds) / test 614 |
| ddti | DDTI (TNSCUI-format re-release, ships in TN3K archive) | same archive | not stated | 635 | no |
| tg3k | TG3K thyroid gland (same archive; not a benchmark set) | same archive | not stated | 3,585 | no |
| busi | BUSI breast (zenodo mirror, 629 imgs) | zenodo 21128640 | CC BY 4.0 | 628 | no |
| mmotu | MMOTU 2D ovarian | zenodo 21128657 | CC BY 4.0 | 1,469 | no |
| luss | LUS COVID phantom frames (Leeds) | archive.researchdata.leeds.ac.uk/1263 | CC BY 4.0 | 561 | yes: train 462 / test 99 |
| fugc | FUGC cervical TVS | zenodo 16893174 | CC BY 4.0 | 890 | yes: train 500 / val 90 / test 300 |
| pcosgen_train / pcosgen_test | PCOS ovary US | zenodo 14592001 / 14591782 | CC BY 4.0 | 3,120 / 1,449 | yes (train / test) |
| intrapartum_video | IUGC intrapartum videos, 12 frames/video | zenodo 17655183 | CC BY 4.0 | 9,266 | yes (train/test from folders; **frames from same video share split**) |
| lus_ab | Lung US A/B lines videos, 8 frames/video | zenodo 15582542 | MIT | 608 | no |
| m2us__* | M2-US aggregate (zenodo 23558392), one `source` per sub-dataset (see below) | zenodo 23558392 | CC BY 4.0 | 19,453 | yes: M2-US train/val/test |
| focus | FOCUS fetal 4-chamber | zenodo 14597550 | CC BY 4.0 | 0 | all 300 are exact duplicates of Fetal Planes images (removed) |

M2-US sub-datasets that made it in (taken): Head_Position 4,189; Sacral_Position 751; USAnotAI_master 361;
A_Dataset_of_Lung_Ultrasound_Images 1,017; HCC_Hemangioma_5466 5,366; Thyroid_Nodule_Detection_and_Classification_5_00
(TN5000) 4,874; uterine_fibroid_ultrasound_images_871 860; 4000_700 2,035. M2-US copies of FETAL_PLANES, FUGC were 100%
exact duplicates of the direct downloads and dropped. M2-US images that near-match (dHash) an image of another source are dropped.

## Leakage warnings for downstream evaluation (IMPORTANT)
- Benchmark sets with an official test split: **fetal_planes (test), tn3k (test)**, luss (test), fugc (test). Exclude `orig_split==test`.
- Benchmark sets with NO official split (busbra, busi, aul, mmotu, ddti, psfhs): exclude by `source` entirely if used downstream
  (benchmark split unknown), or define your own split by patient id.
- `benchmark_overlap` column flags M2-US sub-datasets that are re-releases of benchmark data (currently `UF1990` for the
  uterine fibroid subset; `TN5000(not-benchmark)` is informational). Exclude any row with a benchmark name there.
- M2-US `test` rows are the M2-US test split (not pretraining-safe if you evaluate on M2-US).
- Video frames: split labels hold for all frames of a video, but frames within one video are highly correlated.
- Images may share content across sources under re-encoding/resizing (only exact + exact-dHash vs other sources for m2us are removed).

## Labels locations (for downstream tasks)
- Fetal Planes labels: `data/raw/fetal_planes/FETAL_PLANES_ZENODO/FETAL_PLANES_DB_data.csv` (`;`-separated; columns
  Image_name;Patient_num;Plane;Brain_plane;Operator;US_Machine;Train — last column is `"Train "` with trailing space; 1=train, 0=test);
  images in `.../Images/<Image_name>.png`.
- TN3K: `data/raw/tn3k/tn3k/Thyroid Dataset/tn3k/{trainval-image,trainval-mask,test-image,test-mask}` + `tn3k-trainval-fold{0..4}.json`.

## Skipped / failed
| source | reason |
|---|---|
| STMUS (mendeley 3jykz7wz8d), UF1990 (552zbvzwrk), CUBS (m7ndn58sv6) | Mendeley file host returns HTTP 403 to automated clients; I did not try to circumvent it. Download manually in a browser if wanted (URLs in `sources.py`). UF1990 partially covered by the M2-US uterine fibroid subset. |
| KidneyUS | requires registration form (Qualtrics) |
| NerveSeg | Kaggle competition, login required |
| CAMUS | not verified login-free; M2-US contains a CAMUS segmentation subset that came out empty (NIfTI) |
| Luminous | request form at Concordia |
| GIST514 | public Google Drive folder, but gdown folder download was very slow/unfinished at time of report (CC BY-NC-SA); partial files in `data/downloads/gist514`; not in the pool |
| cca_imt (zenodo 23098462) | only proprietary .CRI files (2 TIFs) |
| BCMID (12.9 GB, mixed mammography), micro-US prostate (3.5 GB), PFUS1 (5.8 GB), SULM (>15 GB) | size/modality: skipped under scope change |
| BUSI original (cu.edu.eg page) | no direct link; used zenodo mirror |
