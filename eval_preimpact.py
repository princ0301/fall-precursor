"""Pre-impact evaluation: alert must fire strictly BEFORE the annotated impact (end of fall); lead time is
measured to impact. Also reports how many first alerts were true anticipation (before onset) vs pre-impact
(after onset, before impact). Causal: alert time = last frame of the window. Score choices:
  fall  -> p_fall            risk -> p_precursor + p_fall
"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
import eval_scores as E


def impact_frames(df, interim):
    out = {}
    for (room, video), g in df.groupby(["room", "video"]):
        d = np.load(Path(interim) / room / f"{video}.npz")
        out[(room, video)] = int(d["impact_frame"])
    return out


def run(df, score, thr, interim, k=1, refractory=5.0, horizon=3.0):
    df = df.copy()
    df["precursor_score"] = df["p_fall"] if score == "fall" else df["p_precursor"] + df["p_fall"]
    hours = E.video_durations_hours(df, interim)
    imp = impact_frames(df, interim)
    vids = E.smooth_k(E.per_video(df, alert_pos="end"), k)
    onsets = {}
    for v in vids:
        if v["onset"] != E.NO_FALL:
            onsets[(v["room"], v["video"])] = v["onset"] / v["fps"]
            v["onset"] = imp[(v["room"], v["video"])]          # target event := impact
    m = E.metrics(vids, thr, horizon, refractory, hours)
    pre, post = 0, 0
    for v in vids:
        if v["onset"] == E.NO_FALL: continue
        tgt = v["onset"] / v["fps"]
        ok = (v["s"] >= thr) & (v["t"] < tgt) & (tgt - v["t"] <= horizon)
        if ok.any():
            if v["t"][ok][0] < onsets[(v["room"], v["video"])]: pre += 1
            else: post += 1
    m["first_alert_before_onset"], m["first_alert_after_onset"] = pre, post
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="CSV files/globs from run_scores_v2.py")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--score", choices=["fall", "risk"], default="fall")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.9])
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--csv-out", default=None)
    a = ap.parse_args()
    rows = []
    for p_ in E.expand(a.scores):
        m_ = E.NAME_RE.match(Path(p_).stem)
        model, room, seed = (m_.group(1), m_.group(2), int(m_.group(3))) if m_ else ("?", Path(p_).stem, 0)
        d = pd.read_csv(p_); d["source"] = Path(p_).stem
        for thr in a.thresholds:
            r = run(d, a.score, thr, a.interim, a.k); r.update(model=model, room=room, seed=seed, thr=thr)
            rows.append(r)
    res = pd.DataFrame(rows)
    if a.csv_out: res.to_csv(a.csv_out, index=False)
    print(f"score={a.score} | k={a.k} | target=impact (alert must precede end of fall) | causal | negatives = Office + Lecture_room pooled")
    for model in sorted(res.model.unique()):
        print(f"\n=== {model.upper()} | mean+-sd over seeds ===")
        print(f"{'room':<16}{'thr':>5}{'seeds':>6}{'falls':>6}{'detect':>12}{'lead-to-impact s':>19}{'before-onset share':>20}{'FAR':>10}{'FA/h':>12}{'events/h':>14}")
        for room in sorted(res[res.model == model].room.unique()):
            for thr in a.thresholds:
                g = res[(res.model == model) & (res.room == room) & (res.thr == thr)]
                share = (g.first_alert_before_onset / g.first_alert_before_onset.add(g.first_alert_after_onset).replace(0, np.nan))
                print(f"{room:<16}{thr:>5.2f}{len(g):>6}{int(g.n_fall.iloc[0]):>6}{E.pm(g.DR, pct=True):>12}{E.pm(g.lead_mean):>19}"
                      f"{E.pm(share, pct=True):>20}{E.pm(g.FAR, pct=True):>10}{E.pm(g.FA_per_hour, nd=1):>12}{int(g.events.mean()):>6}/{g.footage_h.iloc[0]:.2f}h")
        print(f"--- {model.upper()} macro-average over rooms ---")
        for thr in a.thresholds:
            g = res[(res.model == model) & (res.thr == thr)]
            ps = g.groupby("seed")[["DR", "lead_mean", "FAR", "FA_per_hour"]].mean()
            print(f"{'ALL ROOMS':<16}{thr:>5.2f}{len(ps):>6}{int(g.n_fall.sum()/max(len(ps),1)):>6}{E.pm(ps.DR, pct=True):>12}{E.pm(ps.lead_mean):>19}{'':>20}{E.pm(ps.FAR, pct=True):>10}{E.pm(ps.FA_per_hour, nd=1):>12}")