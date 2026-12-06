import numpy as np
from pathlib import Path

root = Path("data/interim")
print(f"{'room':<24}{'vids':>5}{'falls':>6}{'frames':>8}{'fps min/mean/max':>20}{'miss%':>7}  {'x range':<14}{'y range':<14}{'vis range':<12}")
for room in sorted(p for p in root.iterdir() if p.is_dir()):
    files = sorted(room.glob("*.npz"))
    if not files:
        continue
    frames = falls = missing = 0
    fps_list, xs, ys, vs, vis_unique = [], [], [], [], set()
    for f in files:
        d = np.load(f)
        kp = d["keypoints"]
        frames += len(kp)
        missing += np.isnan(kp).any(axis=(1, 2)).sum()
        falls += int(d["onset_frame"]) >= 0
        fps_list.append(float(d["fps"]))
        xs.append((np.nanmin(kp[..., 0]), np.nanmax(kp[..., 0])))
        ys.append((np.nanmin(kp[..., 1]), np.nanmax(kp[..., 1])))
        vs.append((np.nanmin(kp[..., 2]), np.nanmax(kp[..., 2])))
    r = lambda a: f"[{min(v[0] for v in a):.2f},{max(v[1] for v in a):.2f}]"
    print(f"{room.name:<24}{len(files):>5}{falls:>6}{frames:>8}"
          f"{min(fps_list):>8.1f}/{np.mean(fps_list):.1f}/{max(fps_list):.1f}"
          f"{100*missing/max(frames,1):>7.1f}  {r(xs):<14}{r(ys):<14}{r(vs):<12}")