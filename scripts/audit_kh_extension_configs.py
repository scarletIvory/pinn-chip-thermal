from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
BASE_PATH = ROOT / "configs/pinn_inverse_kh_formal.yaml"
SPECS = {
    "configs/pinn_inverse_kh_init_k_low.yaml": ("inverse", "initial_k", 0.02),
    "configs/pinn_inverse_kh_init_k_high.yaml": ("inverse", "initial_k", 0.15),
    "configs/pinn_inverse_kh_init_h_low.yaml": ("inverse", "initial_h", 0.04),
    "configs/pinn_inverse_kh_init_h_high.yaml": ("inverse", "initial_h", 0.30),
    "configs/pinn_inverse_kh_sensors8.yaml": ("sampling", "Ndata", 8),
    "configs/pinn_inverse_kh_sensors32.yaml": ("sampling", "Ndata", 32),
    "configs/pinn_inverse_kh_noise001.yaml": ("sampling", "noise_level", 0.01),
}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main() -> None:
    base = load(BASE_PATH)
    checks = []
    for relative, (section, key, expected) in SPECS.items():
        path = ROOT / relative
        actual = load(path)
        check = copy.deepcopy(base)
        check["run_id"] = actual["run_id"]
        check[section][key] = expected
        passed = actual == check and actual[section][key] == expected
        checks.append({"config": relative, "only_change": f"{section}.{key}", "expected": expected, "passed": passed})
    payload = {
        "status": "passed" if all(item["passed"] for item in checks) else "failed",
        "base": str(BASE_PATH.relative_to(ROOT)),
        "checks": checks,
    }
    output = ROOT / "results/kh_extension_config_audit.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{payload['status']}: {sum(item['passed'] for item in checks)}/{len(checks)} configs")
    print(output)
    if payload["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
