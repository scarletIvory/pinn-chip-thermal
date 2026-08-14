from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_mlp_baseline import train_mlp_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a data-only MLP using the same sensor observations")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(train_mlp_baseline(args.config))


if __name__ == "__main__":
    main()

