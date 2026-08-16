from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_inverse import train_inverse


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer configured thermal parameters with a PINN")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(train_inverse(args.config))


if __name__ == "__main__":
    main()
