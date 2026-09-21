# fall-precursor

Skeleton-based **fall precursor detection**: recognizing the seconds of instability that precede a fall, rather than detecting the fall itself after it has already happened. Built entirely on vision (ordinary RGB video, no wearable sensors), using pose estimation and temporal models, and evaluated with a lead-time-at-fixed-false-alarm-rate metric rather than plain accuracy. 

---

## 1. What this project actually does

Most automated fall-monitoring systems detect a fall only after impact — useful for speeding up medical response, but too late to prevent the injury itself. This project instead classifies short skeleton-sequence windows into three classes:

- **normal** — ordinary activity
- **precursor** — the ~1 second of instability immediately before a fall
- **fall** — the fall and impact itself

Skeletons are extracted from video using MediaPipe's Pose Landmarker (33 joints), and three models are compared: a Random Forest baseline on hand-crafted kinematic features, a BiLSTM, and a custom-built ST-GCN (spatial-temporal graph convolutional network) using the skeleton's own joint connectivity.

The headline evaluation isn't accuracy — it's **lead time at a fixed false-alarm rate**: for a given tolerance on how often the system cries wolf, how much warning does it give before a real fall, and what fraction of falls does it catch at all? This mirrors the standard evaluation used in traffic-accident-anticipation research (mean time-to-accident).

### Headline results (see the paper for full detail and honest caveats)

| Test | Detection rate | False-alarm rate | Lead time |
|---|---|---|---|
| Cross-room (Le2i, 4 rooms, leave-one-out) | 39% | 16% | 1.16s |
| Cross-dataset (train Le2i, test UP-Fall) | 21% | 36% | 1.54s |

Cross-dataset generalization is real but meaningfully weaker than cross-room generalization — expected, since it involves a different camera, frame rate, and an entirely disjoint set of actors. The paper also reports a genuinely unresolved finding: which model (ST-GCN vs. BiLSTM) generalizes best is **room-dependent**, not universal, with two tested explanatory hypotheses (one ruled out, one left open).

---

## 2. Project structure

```
fall-precursor/
├── configs/                      # experiment config files
├── data/
│   ├── raw/                      # downloaded source videos/images (gitignored)
│   ├── interim/                  # per-video extracted skeletons + labels (.npz)
│   └── processed/                # final windows.npy + labels.csv, ready to train on
├── models/                       # pose_landmarker_lite.task, trained checkpoints (gitignored)
├── src/fallprecursor/
│   ├── pose/                     # pose extraction (video + image-sequence), visualization
│   ├── data/                     # labeling, windowing, splits, dataset-specific parsers
│   ├── features/                 # hand-crafted kinematic features for the RF baseline
│   ├── models/                   # RF, BiLSTM, ST-GCN, model factory
│   ├── training/                 # generic train/eval loop, losses, early stopping
│   ├── evaluation/                # metrics, lead-time curve, aggregation, diagnostics
│   └── utils/                    # checkpoint save/load
├── scripts/                      # thin CLI entry points — see Section 4 below
├── pyproject.toml
└── README.md                     # this file
```

**Design principle:** `scripts/` stays thin (argument parsing + orchestration only); all real logic lives in `src/fallprecursor/`.
---

## 3. Setup

```powershell
uv sync --extra dev
```

This creates `.venv` and installs everything pinned in `pyproject.toml` — numpy, pandas, torch, scikit-learn, xgboost, mediapipe, opencv, matplotlib, pytest.

**Download the pose estimation model** (small, one-time):

```powershell
uv run python scripts/download_pose_model.py
```

---

## 4. Full pipeline, step by step

### 4.1 Data sources

This project uses two independent datasets:

**Le2i Fall Detection Dataset** — direct download, no registration required:
```powershell
kaggle datasets download -d tuyenldvn/falldataset-imvia -p data/raw --unzip
```
Rooms used: `Coffee_room_01`, `Coffee_room_02`, `Home_01`, `Home_02` (contain annotated falls), plus `Office` and `Lecture_room` (no falls at all — used only to give false-alarm testing a real denominator, never for training).

**UP-Fall** — two parts:
- **Fall data**: the "Improved 3D Skeletons UP-Fall Dataset" (Koffi et al.) from [Zenodo](https://zenodo.org/records/12773013) or its [GitHub mirror](https://github.com/Tresor-Koffi/3D_skeletons-UP-Fall-Dataset) — already-extracted MediaPipe skeletons with expert-validated impact labels, a few MB per subject.
- **No-fall data**: since the above contains fall trials only, normal/ADL footage is pulled separately and directly from the raw UP-Fall release via the [HAR-UP selection interface](https://sites.google.com/up.edu.mx/har-up/) (Subject → Activity → Trial → Camera1), then run through our own pose extraction.

See `paper/paper.pdf` Section 4.6 for the full story of why this two-part approach was necessary (short version: raw UP-Fall is ~850GB and its improved-skeleton derivative turned out to omit ADL activities entirely, despite its own documentation claiming otherwise).

### 4.2 Extract poses

```powershell
# Le2i (repeat per room)
uv run python scripts/extract_poses.py --room-dir "data/raw/Coffee_room_01"

# UP-Fall falls (repeat per subject, from the Koffi skeleton CSVs)
uv run python scripts/extract_upfall_falls.py --csv-dir "subject1" --room-name "UpFall_Subject1_Falls"

# UP-Fall no-fall ADL trials (repeat per downloaded trial)
uv run python scripts/extract_upfall_adl.py --image-dir "data/raw/Subject1Activity6Trial1" --room-name "UpFall_Subject1" --video-name "A6T1"
```

Each produces a `.npz` per video under `data/interim/<room>/<video>.npz` — keypoints, frame labels, onset/impact frame, and fps.

### 4.3 Build training windows

```powershell
uv run python scripts/build_windows.py
```

Scans every room under `data/interim/`, slices into 30-frame sliding windows (configurable via `--window-length`/`--stride`), and writes `data/processed/windows.npy` + `labels.csv`.

### 4.4 Train and evaluate

```powershell
# Baseline
uv run python scripts/train_baseline.py

# Deep models, pooled in-distribution split
uv run python scripts/train_deep_model.py --model stgcn
uv run python scripts/train_deep_model.py --model lstm

# Leave-one-room-out cross-dataset generalization (single room)
uv run python scripts/cross_dataset_lead_time.py --model stgcn --held-out-room Home_01

# Hold out an entire second dataset by name prefix (the real UP-Fall test)
uv run python scripts/cross_dataset_lead_time.py --model stgcn --held-out-prefix UpFall

# Multi-seed stability check (recommended before trusting any single-seed result —
# see the paper's Section 7.2.1 for why this matters)
uv run python scripts/multi_seed_lead_time.py --model stgcn --held-out-prefix UpFall --seeds 42 43 44 45 46

# Full lead-time-vs-false-alarm-rate curve on the pooled test split
uv run python scripts/evaluate.py --model stgcn --alert-position center
```

**On `--alert-position`:** which frame within a window counts as its "alert time" materially changes reported lead time, especially when comparing different window lengths. Use `center` (the default we settled on after finding this out the hard way — see the paper's Section 8.1 methodological note); `start` and `end` are the two flawed extremes kept for comparison.

### 4.5 Diagnostics and visual checks

```powershell
# Sanity-check pose extraction on one video with a skeleton overlay
uv run python scripts/test_extraction.py --video "data/raw/Coffee_room_01/Videos/video (1).avi"

# Per-room quality/scale/motion statistics
uv run python scripts/room_diagnostics.py

# Visual filmstrip of frames around a fall's onset
uv run python scripts/fall_filmstrip.py --room Home_01 --video "video (1)"
```

### 4.6 Regenerate the paper's figures

```powershell
python paper/generate_figures.py
```

---

## 5. Using a trained model for inference

Train a final model on **all** available data (no held-out test set — this is a deployment artifact, not a research result, and its own accuracy shouldn't be quoted as reproducing any number in the paper):

```powershell
uv run python scripts/train_final_model.py --model stgcn
```

This saves `models/final_model.pt`. Then run it on any new video:

```powershell
uv run python scripts/run_inference.py --video "path/to/some_video.avi"
```

Output is a per-window precursor-probability timeline plus the first alert time, if any:

```
  time (s)  precursor score   alert
      3.80            0.079
      5.00            0.145
      5.80            0.685   ALERT
FIRST ALERT at 5.80s into the video.
---
