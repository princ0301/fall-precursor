import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fallprecursor.models.factory import build_model
from fallprecursor.pose.extractor import extract_pose_sequence, get_video_fps
from fallprecursor.utils.checkpoints import load_checkpoint

PRECURSOR_CLASS = 1
STRIDE = 10


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run fall-precursor detection on a single video using a trained checkpoint."
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/final_model.pt"))
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="override the checkpoint's recommended alert threshold",
    )
    args = parser.parse_args()

    state_dict, metadata = load_checkpoint(args.checkpoint)
    model = build_model(metadata["model_name"], metadata["hidden_size"], metadata["num_classes"])
    model.load_state_dict(state_dict)
    model.eval()

    threshold = args.threshold if args.threshold is not None else metadata["alert_threshold"]
    window_length = metadata["window_length"]

    if args.threshold is None:
        print(
            f"note: using the checkpoint's default threshold ({threshold:.2f}), calibrated loosely "
            f"from the training data's own operating characteristics. This is a starting point, not "
            f"a universal value - false-alarm and detection rates at any fixed threshold can vary "
            f"substantially in a new camera setup or environment (see the paper's cross-dataset "
            f"results). Recalibrate with --threshold once you have footage from your actual deployment."
        )

    print(f"extracting pose from {args.video} ...")
    keypoints = extract_pose_sequence(args.video, args.pose_model)
    fps = get_video_fps(args.video)
    num_frames = keypoints.shape[0]
    print(f"{num_frames} frames extracted, fps={fps:.2f}")

    if num_frames < window_length:
        print("video is shorter than one window; not enough data to run inference.")
        return

    valid_starts, windows = collect_valid_windows(keypoints, window_length)
    if len(windows) == 0:
        print("no windows with complete pose detections; cannot run inference on this video.")
        return

    precursor_scores = compute_precursor_scores(model, windows)
    report_results(valid_starts, precursor_scores, window_length, fps, threshold)


def collect_valid_windows(keypoints: np.ndarray, window_length: int) -> tuple[list[int], list[np.ndarray]]:
    """Slide over keypoints, keeping only windows with no missing-detection frames."""
    num_frames = keypoints.shape[0]
    valid_starts, windows = [], []
    for start in range(0, num_frames - window_length + 1, STRIDE):
        window = keypoints[start:start + window_length]
        if np.isnan(window).any():
            continue
        valid_starts.append(start)
        windows.append(window)
    return valid_starts, windows


@torch.no_grad()
def compute_precursor_scores(model: torch.nn.Module, windows: list[np.ndarray]) -> np.ndarray:
    windows_tensor = torch.from_numpy(np.stack(windows, axis=0)).float()
    probabilities = F.softmax(model(windows_tensor), dim=1)
    return probabilities[:, PRECURSOR_CLASS].numpy()


def report_results(
    valid_starts: list[int],
    precursor_scores: np.ndarray,
    window_length: int,
    fps: float,
    threshold: float,
) -> None:
    print(f"\nthreshold in use: {threshold:.2f}")
    print(f"{'time (s)':>10} {'precursor score':>16} {'alert':>7}")

    first_alert_time = None
    for start, score in zip(valid_starts, precursor_scores):
        center_time = (start + window_length / 2) / fps
        is_alert = score >= threshold
        if is_alert and first_alert_time is None:
            first_alert_time = center_time
        print(f"{center_time:>10.2f} {score:>16.3f} {'ALERT' if is_alert else '':>7}")

    print()
    if first_alert_time is not None:
        print(f"FIRST ALERT at {first_alert_time:.2f}s into the video.")
    else:
        print("no alert raised at this threshold.")


if __name__ == "__main__":
    main()