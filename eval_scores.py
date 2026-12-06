"""Causal anticipation metrics computed from saved per-window scores (see run_scores.py).

Conventions (all explicit, nothing implicit):
  * alert time   : last frame of the window, (start + T - 1) / fps  -> strictly causal
  * valid alert  : score >= threshold, alert time < onset, and onset - alert time <= horizon
  * detection    : a fall video has >= 1 valid alert; lead time = onset - first valid alert
  * FAR          : fraction of no-fall videos with >= 1 window >= threshold (any time)
  * FA / hour    : alert *events* on no-fall footage per hour; scores >= threshold closer
                   than `refractory` seconds are merged into one event
  * CIs          : percentile bootstrap, resampling fall videos and no-fall videos separately
No numpy-only dependency on torch; runs anywhere pandas/numpy are installed.
"""
import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

NO_FALL = -1
VAL_NEG_ROOM = "Lecture_room"   # never trained on; used ONLY to pick the threshold


def load_scores(paths):
    frames = [pd.read_csv(p).assign(source=Path(p).stem) for p in paths]
    return pd.concat(frames, ignore_index=True)


def video_durations_hours(df, interim_dir):
    """Exact footage length per (room, video) from the interim .npz frame counts."""
    out = {}
    for (room, video), g in df.groupby(["room", "video"]):
        npz = Path(interim_dir) / room / f"{video}.npz"
        if npz.exists():
            n = len(np.load(npz)["keypoints"])
        else:  # fallback: last window end
            n = int(g["start_frame"].max() + g["window_length"].iloc[0])
        out[(room, video)] = n / float(g["fps"].iloc[0]) / 3600.0
    return out


def per_video(df, window_length=None, alert_pos="end"):
    """Collapse the window table into one record per video."""
    vids = []
    for (src, room, video), g in df.groupby(["source", "room", "video"], sort=False):
        g = g.sort_values("start_frame")
        fps = float(g["fps"].iloc[0])
        T = int(g["window_length"].iloc[0]) if window_length is None else window_length
        off = {"start": 0, "center": T // 2, "end": T - 1}[alert_pos]
        vids.append(dict(
            source=src, room=room, video=video, fps=fps, onset=int(g["onset_frame"].iloc[0]),
            t=(g["start_frame"].to_numpy() + off) / fps, s=g["precursor_score"].to_numpy(),
        ))
    return vids



def smooth_k(vids, k, stride=10):
    """Alert logic: a window 'fires' only if it and the k-1 windows before it (consecutive, stride apart)
    all score >= thr. Implemented as a rolling minimum of the scores; causal by construction."""
    if k <= 1:
        return vids
    out = []
    for v in vids:
        s, t = v["s"], v["t"]
        sm = s.copy()
        run = 1
        for i in range(len(s)):
            if i > 0 and abs((t[i] - t[i - 1]) * v["fps"] - stride) < 1e-6:
                run += 1
            else:
                run = 1
            sm[i] = s[i - k + 1:i + 1].min() if run >= k else 0.0
        out.append({**v, "s": sm})
    return out


def auroc(pos, neg):
    """Window-level AUROC via the Mann-Whitney rank statistic."""
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pick_threshold(val_vids, target_fa_per_hour, hours, refractory, grid):
    """Smallest threshold whose false-alarm rate on the validation negatives is <= target."""
    for thr in grid:
        m = metrics(val_vids, thr, 1e9, refractory, hours)
        if m["FA_per_hour"] <= target_fa_per_hour:
            return float(thr)
    return float(grid[-1])


def metrics(vids, thr, horizon, refractory, hours):
    falls = [v for v in vids if v["onset"] != NO_FALL]
    norms = [v for v in vids if v["onset"] == NO_FALL]
    det, leads, early_only = 0, [], 0
    for v in falls:
        onset_t = v["onset"] / v["fps"]
        hit = (v["s"] >= thr) & (v["t"] < onset_t)
        in_h = hit & (onset_t - v["t"] <= horizon)
        if in_h.any():
            det += 1
            leads.append(onset_t - v["t"][in_h][0])
        elif hit.any():
            early_only += 1          # alerted, but only earlier than the horizon
    far = np.mean([(v["s"] >= thr).any() for v in norms]) if norms else np.nan
    events, hrs = 0, 0.0
    for v in norms:
        t = v["t"][v["s"] >= thr]
        if len(t):
            events += 1 + int((np.diff(t) > refractory).sum())
        hrs += hours.get((v["room"], v["video"]), np.nan)
    return dict(
        n_fall=len(falls), n_norm=len(norms),
        DR=det / len(falls) if falls else np.nan,
        lead_mean=float(np.mean(leads)) if leads else np.nan,
        lead_median=float(np.median(leads)) if leads else np.nan,
        early_only=early_only, FAR=far, FA_per_hour=events / hrs if hrs > 0 else np.nan, events=events,
        footage_h=hrs,
    )


def bootstrap(vids, thr, horizon, refractory, hours, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    falls = [v for v in vids if v["onset"] != NO_FALL]
    norms = [v for v in vids if v["onset"] == NO_FALL]
    rows = []
    for _ in range(n_boot):
        f = [falls[i] for i in rng.integers(0, len(falls), len(falls))] if falls else []
        n = [norms[i] for i in rng.integers(0, len(norms), len(norms))] if norms else []
        rows.append(metrics(f + n, thr, horizon, refractory, hours))
    b = pd.DataFrame(rows)
    return {k: (np.nanpercentile(b[k], 2.5), np.nanpercentile(b[k], 97.5))
            for k in ["DR", "lead_mean", "lead_median", "FAR", "FA_per_hour"]}


def fmt(x, ci=None, pct=False, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    sc = 100 if pct else 1
    d = 0 if pct else nd
    s = f"{x*sc:.{d}f}" + ("%" if pct else "")
    if ci:
        s += f" [{ci[0]*sc:.{d}f}, {ci[1]*sc:.{d}f}]"
    return s


def pm(vals, pct=False, nd=2):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return "n/a"
    sc = 100 if pct else 1
    d = 0 if pct else nd
    return f"{v.mean()*sc:.{d}f}\u00b1{v.std(ddof=0)*sc:.{d}f}" + ("%" if pct else "")


NAME_RE = re.compile(r"^(lstm|stgcn)_(.+)_s(\d+)$")


def fmt(x, ci=None, pct=False, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    sc = 100 if pct else 1
    d = 0 if pct else nd
    s = f"{x*sc:.{d}f}" + ("%" if pct else "")
    if ci:
        s += f" [{ci[0]*sc:.{d}f}, {ci[1]*sc:.{d}f}]"
    return s


def pm(vals, pct=False, nd=2):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return "n/a"
    sc = 100 if pct else 1
    d = 0 if pct else nd
    return f"{v.mean()*sc:.{d}f}\u00b1{v.std(ddof=0)*sc:.{d}f}" + ("%" if pct else "")


def expand(patterns):
    paths = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        paths += hits if hits else [p]
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True, help="CSV files or globs written by run_scores.py")
    ap.add_argument("--interim", default="data/interim")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 0.7, 0.8, 0.9],
                    help="fixed thresholds (ignored when --select-fa is given)")
    ap.add_argument("--select-fa", type=float, nargs="+", default=None,
                    help="pick the threshold on Lecture_room so that false alarms/hour <= this target; test excludes Lecture_room")
    ap.add_argument("--k", type=int, default=1, help="alert logic: require k consecutive windows above threshold")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--alert-pos", choices=["start", "center", "end"], default="end")
    ap.add_argument("--horizon", type=float, default=3.0, help="seconds before onset in which an alert counts")
    ap.add_argument("--refractory", type=float, default=5.0)
    ap.add_argument("--boot", type=int, default=0, help="bootstrap CIs (single-file, fixed-threshold mode only)")
    ap.add_argument("--csv-out", default=None)
    a = ap.parse_args()

    paths = expand(a.scores)
    sel = a.select_fa is not None
    print(f"{len(paths)} score files | alert={a.alert_pos} | horizon={a.horizon}s | refractory={a.refractory}s | k={a.k} | "
          + (f"threshold chosen on {VAL_NEG_ROOM} for FA/h targets {a.select_fa}" if sel else f"fixed thresholds {a.thresholds}"))
    grid = np.round(np.arange(0.02, 1.0, 0.02), 2)
    settings = a.select_fa if sel else a.thresholds
    rows = []
    for p in paths:
        m = NAME_RE.match(Path(p).stem)
        model, room, seed = (m.group(1), m.group(2), int(m.group(3))) if m else ("?", Path(p).stem, 0)
        df = load_scores([p])
        hours = video_durations_hours(df, a.interim)
        test_df = df[df.room != VAL_NEG_ROOM] if sel else df
        vids = smooth_k(per_video(test_df, alert_pos=a.alert_pos), a.k, a.stride)
        val_vids = smooth_k(per_video(df[df.room == VAL_NEG_ROOM], alert_pos=a.alert_pos), a.k, a.stride) if sel else None
        au = auroc(test_df.loc[test_df.label == 1, "precursor_score"].to_numpy(),
                   test_df.loc[test_df.label == 0, "precursor_score"].to_numpy())
        for setting in settings:
            thr = pick_threshold(val_vids, setting, hours, a.refractory, grid) if sel else setting
            r = metrics(vids, thr, a.horizon, a.refractory, hours)
            r.update(model=model, room=room, seed=seed, thr=thr, setting=setting, auroc=au)
            if sel:
                r["val_FA_per_hour"] = metrics(val_vids, thr, 1e9, a.refractory, hours)["FA_per_hour"]
            if a.boot and len(paths) == 1 and not sel:
                ci = bootstrap(vids, thr, a.horizon, a.refractory, hours, a.boot)
                print(f"thr {thr:.2f}: DR {fmt(r['DR'], ci['DR'], pct=True)}  lead {fmt(r['lead_mean'], ci['lead_mean'])}  "
                      f"FAR {fmt(r['FAR'], ci['FAR'], pct=True)}  FA/h {fmt(r['FA_per_hour'], ci['FA_per_hour'], nd=1)}")
            rows.append(r)
    res = pd.DataFrame(rows)
    if a.csv_out:
        res.to_csv(a.csv_out, index=False)
    if len(paths) == 1 and a.boot and not sel:
        return

    lab = "target FA/h" if sel else "thr"
    for model in sorted(res.model.unique()):
        print(f"\n=== {model.upper()}: mean\u00b1sd over seeds, per held-out room | window-level AUROC precursor-vs-normal: "
              f"{pm(res[res.model == model].drop_duplicates(['room','seed']).auroc, nd=2)} ===")
        print(f"{'room':<16}{lab:>12}{'thr used':>10}{'falls':>6}{'detection':>13}{'mean lead s':>14}{'median lead s':>15}{'test FAR':>11}{'test FA/h':>11}")
        for room in sorted(res[res.model == model].room.unique()):
            for st in settings:
                g = res[(res.model == model) & (res.room == room) & (res.setting == st)]
                print(f"{room:<16}{st:>12.2f}{g.thr.mean():>10.2f}{int(g.n_fall.iloc[0]):>6}{pm(g.DR, pct=True):>13}{pm(g.lead_mean):>14}"
                      f"{pm(g.lead_median):>15}{pm(g.FAR, pct=True):>11}{pm(g.FA_per_hour, nd=1):>11}")
        print(f"--- {model.upper()} macro-average over rooms ---")
        for st in settings:
            g = res[(res.model == model) & (res.setting == st)]
            ps = g.groupby("seed")[["thr", "DR", "lead_mean", "lead_median", "FAR", "FA_per_hour"]].mean()
            print(f"{'ALL ROOMS':<16}{st:>12.2f}{ps.thr.mean():>10.2f}{int(g.n_fall.sum()/max(len(ps),1)):>6}{pm(ps.DR, pct=True):>13}"
                  f"{pm(ps.lead_mean):>14}{pm(ps.lead_median):>15}{pm(ps.FAR, pct=True):>11}{pm(ps.FA_per_hour, nd=1):>11}")


if __name__ == "__main__":
    main()