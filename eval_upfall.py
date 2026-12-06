"""Window-level cross-dataset check on UP-Fall (Le2i -> UP-Fall), no lead-time claim.

Why window-level: UP-Fall fall clips are 100 frames with impact near frame 30, so a 30-frame window can
rarely end before impact; clip length and construction differ between fall clips and daily-activity clips.
Positives : windows labelled 'precursor' (the ~30 frames before impact: the falling motion itself).
Negatives : windows from the daily-activity (ADL) recordings.
Reports AUROC (95% CI by resampling videos) for three scores, and the same for post-impact windows.
"""
import argparse
import numpy as np, pandas as pd
import eval_scores as E


def auc_ci(df, pos_mask, neg_mask, col, n_boot=300, seed=0):
    P, N = df[pos_mask], df[neg_mask]
    point = E.auroc(P[col].to_numpy(), N[col].to_numpy())
    rng = np.random.default_rng(seed)
    pv = [g[col].to_numpy() for _, g in P.groupby(["room", "video"])]
    nv = [g[col].to_numpy() for _, g in N.groupby(["room", "video"])]
    vals = []
    for _ in range(n_boot):
        p = np.concatenate([pv[i] for i in rng.integers(0, len(pv), len(pv))])
        n = np.concatenate([nv[i] for i in rng.integers(0, len(nv), len(nv))])
        vals.append(E.auroc(p, n))
    return point, np.percentile(vals, 2.5), np.percentile(vals, 97.5), len(pv), len(nv), len(P), len(N)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    for path in E.expand(a.scores):
        d = pd.read_csv(path)
        d["risk"] = d.p_precursor + d.p_fall
        is_fall_clip = d.room.str.endswith("Falls")
        adl = ~is_fall_clip & (d.label == 0)
        print(f"\n{path}")
        for name, pos in [("pre-impact windows (label=precursor)", is_fall_clip & (d.label == 1)),
                          ("post-impact windows (label=fall)", is_fall_clip & (d.label == 2))]:
            for col in ["p_precursor", "p_fall", "risk"]:
                pt, lo, hi, npv, nnv, npw, nnw = auc_ci(d, pos, adl, col, a.boot)
                print(f"  {name:38s} score={col:11s} AUROC {pt:.2f} [{lo:.2f}, {hi:.2f}]   ({npv} clips/{npw} windows vs {nnv} ADL videos/{nnw} windows)")