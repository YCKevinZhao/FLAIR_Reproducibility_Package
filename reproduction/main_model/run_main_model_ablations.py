"""Train FLAIR ablation variants on the fixed Random and Scaffold splits."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import os
from pathlib import Path
import subprocess
import sys


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MORE_WEIGHTS = PACKAGE_ROOT / "models" / "pretrained" / "MORE.pth"
ABLATION_OVERRIDES = {
    "A0": {
        "output_root": "Ablation_A0_Full_Model_HPO30",
        "graph_transformer_readout": "self_attention",
        "solvent_graph_transformer_hidden": 128,
        "solvent_graph_transformer_out": 128,
        "solvent_graph_transformer_heads": 4,
        "early_stopping_patience": 50,
    },
    "A1": {
        "output_root": "Ablation_A1_Without_Pretrained_Chemical_Prior_Representation_HPO30",
        "solute_encoder_type": "graph_transformer",
    },
    "A2": {
        "output_root": "Ablation_A2_Without_Solute_Graph_Transformer_HPO30",
        "solute_encoder_type": "graph_transformer_more_online_ln_adapter_only",
    },
    "A3": {
        "output_root": "Ablation_A3_Without_Solvent_Graph_Transformer_HPO30",
        "solvent_graph_encoder_type": None,
        "fusion_type": "concat",
    },
    "A4": {
        "output_root": "Ablation_A4_Without_Solute_Solvent_Interaction_Representation_HPO30",
        "fusion_type": "concat",
    },
}


def development_csv(split: str, run_idx: int) -> Path:
    label = f"{split.title()}_{run_idx}"
    return PACKAGE_ROOT / "data" / "splits" / "development" / f"development_{label}.csv"


def check_inputs(splits: list[str], run_indices: list[int]) -> None:
    if not MORE_WEIGHTS.is_file():
        raise FileNotFoundError(MORE_WEIGHTS)
    for split in splits:
        for run_idx in run_indices:
            path = development_csv(split, run_idx)
            with path.open(newline="", encoding="utf-8-sig") as handle:
                labels = Counter(row["split"] for row in csv.DictReader(handle))
            if set(labels) != {"Train", "Val", "Test"}:
                raise ValueError(f"{path.name} must contain Train, Val, and Test rows.")
            print(f"{path.stem}: Train={labels['Train']}, Val={labels['Val']}, Test={labels['Test']}")


def run_ablation_single(variant: str, split: str, run_idx: int, output_root: Path) -> None:
    from run_model_training_workflow import RUNS_BY_SPLIT, run_one
    from run_online_model_fivefold_training import VARIANT_CONFIG

    overrides = ABLATION_OVERRIDES[variant]
    config = {
        **VARIANT_CONFIG,
        **overrides,
        "output_root": str(output_root / overrides["output_root"]),
        "more_weight_path": str(MORE_WEIGHTS),
        "use_split_column": True,
        "best_model_name": "best_by_val_r2.pt",
        "final_test_csv_name": "FinalTest.csv",
    }
    split_files = [str(development_csv(split, index)) for index in range(1, 6)]
    RUNS_BY_SPLIT[split] = [
        (f"{split.title()}_{index}", path, path, path)
        for index, path in enumerate(split_files, start=1)
    ]
    print(f"[Ablation] {variant} output: {config['output_root']}", flush=True)
    run_one(variant_config=config, split=split, run_idx=run_idx)


def launch_grid(variants: list[str], splits: list[str], run_indices: list[int], output_root: Path) -> None:
    script = Path(__file__).resolve()
    flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
    for variant in variants:
        for split in splits:
            for run_idx in run_indices:
                print(f"[Ablation] Starting {variant} / {split.title()}_{run_idx}", flush=True)
                subprocess.run(
                    [
                        sys.executable, str(script), "--variant", variant,
                        "--split", split, "--single_run", str(run_idx),
                        "--output-root", str(output_root),
                    ],
                    check=True,
                    creationflags=flags,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["all", *ABLATION_OVERRIDES], default="all")
    parser.add_argument("--split", choices=["both", "scaffold", "random"], default="both")
    parser.add_argument("--single_run", type=int, choices=range(1, 6), help="Run only this partition.")
    parser.add_argument("--output-root", type=Path, default=PACKAGE_ROOT / "results" / "ablation_training")
    parser.add_argument("--check", action="store_true", help="Check the selected inputs without training.")
    args = parser.parse_args()
    variants = list(ABLATION_OVERRIDES) if args.variant == "all" else [args.variant]
    splits = ["scaffold", "random"] if args.split == "both" else [args.split]
    run_indices = list(range(1, 6)) if args.single_run is None else [args.single_run]
    output_root = args.output_root.expanduser().resolve()

    if args.check:
        check_inputs(splits, run_indices)
    elif len(variants) == len(splits) == len(run_indices) == 1:
        run_ablation_single(variants[0], splits[0], run_indices[0], output_root)
    else:
        launch_grid(variants, splits, run_indices, output_root)


if __name__ == "__main__":
    main()
