$ErrorActionPreference = "Stop"
python -m pytest -q
python scripts/run_fdm.py --config configs/fdm_base.yaml
python scripts/run_forward.py --config configs/pinn_forward_smoke.yaml
python scripts/run_inverse.py --config configs/pinn_inverse_k_smoke.yaml
python scripts/run_mlp_baseline.py --config configs/mlp_baseline_smoke.yaml
