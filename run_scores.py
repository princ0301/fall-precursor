"""Train one model for one held-out setting and save per-window precursor scores.

Mirrors fallprecursor.evaluation.experiments.run_cross_dataset_lead_time, but
(a) keeps UpFall rooms and the normal-only rooms out of training, as the paper
states, and (b) saves scores so any alert-timing convention can be evaluated
afterwards without retraining.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from fallprecursor.data.dataset import SkeletonWindowDataset, load_processed_dataset
from fallprecursor.data.splits import split_by_subject_two_way
from fallprecursor.evaluation.metrics import macro_f1
from fallprecursor.evaluation.reporting import compute_precursor_scores
from fallprecursor.models.factory import build_model
from fallprecursor.training.losses import build_weighted_cross_entropy
from fallprecursor.training.trainer import train_model

LE2I_ANNOTATED = ["Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02"]
NORMAL_ONLY = ["Office", "Lecture_room"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "stgcn"], required=True)
    ap.add_argument("--held-out", required=True, help="a Le2i room name, or 'UpFall'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out-dir", type=Path, default=Path("scores"))
    ap.add_argument("--hidden-size", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.85)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    windows, labels, group_ids = load_processed_dataset(args.processed_dir)
    df = pd.read_csv(args.processed_dir / "labels.csv")
    rooms = df["room"].to_numpy()

    if args.held_out == "UpFall":
        held_mask = np.char.startswith(rooms.astype(str), "UpFall")
        train_pool = np.isin(rooms, LE2I_ANNOTATED)
    else:
        held_mask = (rooms == args.held_out) | np.isin(rooms, NORMAL_ONLY)
        train_pool = np.isin(rooms, LE2I_ANNOTATED) & (rooms != args.held_out)

    pool_idx = np.flatnonzero(train_pool)
    held_idx = np.flatnonzero(held_mask)
    tr_local, va_local = split_by_subject_two_way(group_ids[pool_idx], args.train_frac, args.seed)
    train_idx, val_idx = pool_idx[tr_local], pool_idx[va_local]

    mk = lambda idx, shuffle: DataLoader(SkeletonWindowDataset(windows, labels, idx),
                                         batch_size=args.batch_size, shuffle=shuffle)
    train_loader, val_loader, held_loader = mk(train_idx, True), mk(val_idx, False), mk(held_idx, False)

    model = build_model(args.model, args.hidden_size)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = build_weighted_cross_entropy(labels[train_idx], num_classes=3)
    t0 = time.time()
    hist = train_model(model, train_loader, val_loader, opt, loss_fn, device, args.max_epochs, args.patience,
                       scoring_fn=lambda p, y: macro_f1(p, y, num_classes=3))
    print(f"trained in {time.time()-t0:.0f}s, epochs={len(hist['val_score'])}, best val macro-F1={max(hist['val_score']):.3f}")

    scores = compute_precursor_scores(model, held_loader, device)
    out = df.iloc[held_idx].reset_index(drop=True).copy()
    out["precursor_score"] = scores
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{args.model}_{args.held_out}_s{args.seed}.csv"
    out.to_csv(out_path, index=False)
    print("saved", out_path, len(out), "windows;", "train/val windows:", len(train_idx), len(val_idx))


if __name__ == "__main__":
    main()