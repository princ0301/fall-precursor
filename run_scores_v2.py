"""run_scores_v2: like run_scores.py, but (a) x/y-only input by default, (b) saves ALL three class
probabilities (p_normal, p_precursor, p_fall) so both anticipation (precursor) and pre-impact
(fall onset -> impact) alerting can be evaluated, (c) Lecture_room stays out of training (negatives only)."""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from fallprecursor.data.dataset import SkeletonWindowDataset, load_processed_dataset
from fallprecursor.data.splits import split_by_subject_two_way
from fallprecursor.evaluation.metrics import macro_f1
from fallprecursor.models.lstm import LSTMClassifier
from fallprecursor.models.stgcn import STGCN
from fallprecursor.training.losses import build_weighted_cross_entropy
from fallprecursor.training.trainer import train_model

LE2I = ["Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02"]
NEG = ["Office", "Lecture_room"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "stgcn"], required=True)
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--channels", type=int, choices=[2, 3], default=2, help="2 = x,y only (default); 3 adds visibility")
    ap.add_argument("--train-neg", default=None, choices=[None, "Office", "Lecture_room"],
                    help="use this no-fall room as TRAINING negatives; the other no-fall room becomes the test negatives")
    ap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out-dir", type=Path, default=Path("scores_v2"))
    ap.add_argument("--hidden-size", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    windows, labels, gids = load_processed_dataset(a.processed_dir)
    windows = np.ascontiguousarray(windows[..., :a.channels])
    df = pd.read_csv(a.processed_dir / "labels.csv")
    rooms = df["room"].to_numpy()
    if a.held_out == "UpFall":      # cross-dataset: train on the four annotated Le2i rooms only
        held = df["room"].str.startswith("UpFall").to_numpy()
        pool = np.isin(rooms, LE2I)
    else:
        test_neg = [r for r in NEG if r != a.train_neg]
        held = (rooms == a.held_out) | np.isin(rooms, test_neg)
        pool = (np.isin(rooms, LE2I) & (rooms != a.held_out)) | ((rooms == a.train_neg) if a.train_neg else False)
    pidx, hidx = np.flatnonzero(pool), np.flatnonzero(held)
    tr, va = split_by_subject_two_way(gids[pidx], 0.85, a.seed)
    tr_i, va_i = pidx[tr], pidx[va]
    mk = lambda i, sh: DataLoader(SkeletonWindowDataset(windows, labels, i), batch_size=a.batch_size, shuffle=sh)
    trl, val, hol = mk(tr_i, True), mk(va_i, False), mk(hidx, False)

    model = (STGCN(in_channels=a.channels, num_classes=3, hidden_channels=a.hidden_size) if a.model == "stgcn"
             else LSTMClassifier(33, a.channels, a.hidden_size, 3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = build_weighted_cross_entropy(labels[tr_i], num_classes=3)
    t0 = time.time()
    h = train_model(model, trl, val, opt, lossf, dev, a.max_epochs, a.patience, scoring_fn=lambda p, y: macro_f1(p, y, num_classes=3))
    print(f"trained {time.time()-t0:.0f}s epochs={len(h['val_score'])} best val macro-F1={max(h['val_score']):.3f}")

    model.eval(); P = []
    with torch.no_grad():
        for batch in hol:
            x = batch[0].to(dev)
            P.append(torch.softmax(model(x), dim=1).cpu().numpy())
    P = np.concatenate(P)
    out = df.iloc[hidx].reset_index(drop=True).copy()
    out["p_normal"], out["p_precursor"], out["p_fall"] = P[:, 0], P[:, 1], P[:, 2]
    out["precursor_score"] = P[:, 1]
    a.out_dir.mkdir(exist_ok=True)
    tag = f"_negtrain-{a.train_neg}" if a.train_neg else ""
    f = a.out_dir / f"{a.model}_{a.held_out}{tag}_s{a.seed}.csv"
    out.to_csv(f, index=False); print("saved", f, len(out))


if __name__ == "__main__":
    main()