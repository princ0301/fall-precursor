import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fallprecursor.data.dataset import SkeletonWindowDataset, load_processed_dataset
from fallprecursor.data.splits import split_by_subject_two_way
from fallprecursor.evaluation.metrics import macro_f1
from fallprecursor.models.factory import build_model
from fallprecursor.training.losses import build_weighted_cross_entropy
from fallprecursor.training.trainer import train_model
from fallprecursor.utils.checkpoints import save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train on all available data and export a checkpoint for standalone inference. "
                    "This is a deployment artifact, not a research result: it uses every video "
                    "available rather than holding out a test set, so its own accuracy should not "
                    "be quoted as a reproduction of any number reported in the paper."
    )
    parser.add_argument("--model", choices=["lstm", "stgcn"], default="stgcn")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-path", type=Path, default=Path("models/final_model.pt"))
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--window-length", type=int, default=30)
    parser.add_argument(
        "--alert-threshold", type=float, default=0.60,
        help="precursor-probability threshold saved into the checkpoint as the recommended "
             "default for inference; overridable at inference time",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    windows, labels, group_ids = load_processed_dataset(args.processed_dir)
    train_idx, val_idx = split_by_subject_two_way(group_ids, args.train_frac, args.seed)

    train_loader = DataLoader(SkeletonWindowDataset(windows, labels, train_idx), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(SkeletonWindowDataset(windows, labels, val_idx), batch_size=args.batch_size)

    model = build_model(args.model, args.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = build_weighted_cross_entropy(labels[train_idx], num_classes=3)

    def scoring_fn(predictions, true_labels):
        return macro_f1(predictions, true_labels, num_classes=3)

    train_model(
        model, train_loader, val_loader, optimizer, loss_fn, device,
        args.max_epochs, args.patience, scoring_fn=scoring_fn,
    )

    metadata = {
        "model_name": args.model,
        "hidden_size": args.hidden_size,
        "num_classes": 3,
        "window_length": args.window_length,
        "alert_threshold": args.alert_threshold,
    }
    save_checkpoint(model, args.output_path, metadata)
    print(f"saved trained model to {args.output_path}")


if __name__ == "__main__":
    main()