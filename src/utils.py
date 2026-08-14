from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("Configuration root must be a mapping")
    return config


def save_config(config: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_run_dir(config: dict[str, Any]) -> Path:
    root = Path(config.get("output", {}).get("save_dir", "results"))
    run_id = str(config.get("run_id", "run"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = root / f"{run_id}_{stamp}"
    suffix = 1
    while path.exists():
        path = root / f"{run_id}_{stamp}_{suffix}"
        suffix += 1
    (path / "figures").mkdir(parents=True)
    return path


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "not-a-git-repository"


def environment_record() -> str:
    lines = [
        f"timestamp={datetime.now().isoformat(timespec='seconds')}",
        f"python={sys.version.replace(os.linesep, ' ')}",
        f"platform={platform.platform()}",
        f"git_commit={git_commit()}",
    ]
    try:
        import torch

        lines.extend(
            [
                f"torch={torch.__version__}",
                f"cuda_available={torch.cuda.is_available()}",
                f"cuda_version={torch.version.cuda}",
                "device=" + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
            ]
        )
    except ImportError:
        lines.append("torch=not-installed")
    for package_name, import_name in (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
        ("pandas", "pandas"),
        ("pyyaml", "yaml"),
        ("psutil", "psutil"),
    ):
        try:
            module = __import__(import_name)
            lines.append(f"{package_name}={getattr(module, '__version__', 'unknown')}")
        except ImportError:
            lines.append(f"{package_name}=not-installed")
    return "\n".join(lines) + "\n"


def write_json(data: dict[str, Any], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
