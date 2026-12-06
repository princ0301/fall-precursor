import argparse
from pathlib import Path

import numpy as np

from fallprecursor.evaluation.experiments import run_cross_dataset_lead_time
from fallprecursor.evaluation.reporting import print_lead_time_curve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["lstm", "stgcn"], required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--held-out-room", help="hold out one exact room name, e.g. Home_01")
    group.add_argument("--held-out-prefix", help="hold out every room whose name starts with this, e.g. UpFall")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    thresholds = np.linspace(0.05, 0.95, 19)
    curve = run_cross_dataset_lead_time(
        model_name=args.model,
        processed_dir=args.processed_dir,
        train_frac=args.train_frac,
        seed=args.seed,
        hidden_size=args.hidden_size,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        thresholds=thresholds,
        held_out_room=args.held_out_room,
        held_out_prefix=args.held_out_prefix,
    )
    print_lead_time_curve(curve)


if __name__ == "__main__":
    main()