from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_forward import train_forward
from src.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the same forward PINN protocol for additional seeds")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    base = load_config(args.config)
    for seed in args.seeds:
        config = copy.deepcopy(base)
        config["seed"] = seed
        config["run_id"] = f"{base.get('run_id', 'pinn_forward')}_seed{seed}"
        print(train_forward(config))


if __name__ == "__main__":
    main()
