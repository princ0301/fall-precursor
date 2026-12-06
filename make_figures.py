"""Builds the two figures for the paper from the saved score CSVs.
  fig_timing.pdf : effect of the alert-timing convention (ST-GCN, 3-channel runs in scores/, thr 0.9)
  fig_curves.pdf : pre-impact operating curves (x/y-only runs in scores_v2/), mean over rooms and seeds
Run from the repo root (needs eval_scores.py and eval_preimpact.py next to it):
  uv run --no-sync python make_figures.py
"""
import glob, re, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import eval_scores as E
import eval_preimpact as P

INTERIM = "data/interim"


def macro(files, fn, keys):
    """fn(df)->metrics dict for one file; macro-average over rooms within a seed, then mean/sd over seeds."""
    rows = []
    for f in files:
        m = E.NAME_RE.match(re.sub(r"\.csv$", "", f.replace("\\", "/").split("/")[-1]))
        d = pd.read_csv(f); d["source"] = f
        r = fn(d); r["seed"] = int(m.group(3)); r["room"] = m.group(2)
        rows.append(r)
    df = pd.DataFrame(rows)
    per_seed = df.groupby("seed")[keys].mean()
    return per_seed.mean(), per_seed.std(ddof=0)


def timing_fig(thr=0.9):
    files = sorted(glob.glob("scores/stgcn_*.csv"))
    convs = [("first frame\n(not causal)", "start", 1000), ("center frame\n(not causal)", "center", 1000),
             ("last frame\n(causal)", "end", 1000), ("last frame, 3 s\nhorizon (ours)", "end", 3.0)]
    det, dsd, led, lsd = [], [], [], []
    for _, pos, hor in convs:
        def fn(d, pos=pos, hor=hor):
            hours = E.video_durations_hours(d, INTERIM)
            return E.metrics(E.per_video(d, alert_pos=pos), thr, hor, 5.0, hours)
        m, s = macro(files, fn, ["DR", "lead_mean"])
        det.append(100 * m.DR); dsd.append(100 * s.DR); led.append(m.lead_mean); lsd.append(s.lead_mean)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    x = np.arange(len(convs)); cols = ["#9aa5b1", "#9aa5b1", "#9aa5b1", "#1f6feb"]
    ax[0].bar(x, det, yerr=dsd, color=cols, capsize=3); ax[0].set_ylabel("Detection of falls (%)")
    ax[1].bar(x, led, yerr=lsd, color=cols, capsize=3); ax[1].set_ylabel("Mean warning time (s)")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels([c[0] for c in convs], fontsize=6.5); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("fig_timing.pdf"); print("wrote fig_timing.pdf")


def curves_fig():
    thrs = np.round(np.arange(0.30, 0.96, 0.05), 2)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    for model, col in [("stgcn", "#1f6feb"), ("lstm", "#d1603d")]:
        files = sorted(glob.glob(f"scores_v2/{model}_Coffee*.csv") + glob.glob(f"scores_v2/{model}_Home*.csv"))
        if not files: continue
        xs, ys = [], []
        for t in thrs:
            m, _ = macro(files, lambda d, t=t: P.run(d, "fall", t, INTERIM), ["DR", "FA_per_hour"])
            xs.append(m.FA_per_hour); ys.append(100 * m.DR)
        ax.plot(xs, ys, "-o", ms=3, color=col, label={"stgcn": "ST-GCN", "lstm": "BiLSTM"}[model])
    ax.set_xlabel("False alarms per hour (0.4 h of footage)"); ax.set_ylabel("Falls warned before impact (%)")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("fig_curves.pdf"); print("wrote fig_curves.pdf")


if __name__ == "__main__":
    timing_fig(); curves_fig()