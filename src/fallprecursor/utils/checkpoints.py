from pathlib import Path

import torch


def save_checkpoint(model: torch.nn.Module, path: Path, metadata: dict) -> None:
    """Save a model's weights together with metadata needed to rebuild and use it later.

    metadata should include everything required to reconstruct the model
    architecture (model_name, hidden_size, num_classes) and to run inference
    consistently with how it was trained (window_length, alert_threshold).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)


def load_checkpoint(path: Path) -> tuple[dict, dict]:
    """Load a checkpoint saved by save_checkpoint. Returns (state_dict, metadata)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint["state_dict"], checkpoint["metadata"]