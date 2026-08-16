# 二维瞬态热传导 PINN

本仓库按《PINN二维瞬态热传导项目实施手册_2026-08-14》实现，用于补齐研究生期间 Research Assistant（RA）项目的可复现代码和实验证据。手册 E0–E6（FDM、PINN 正问题、同观测数据 MLP、`k` 反演、传感器/噪声消融及 loss 权重对照）以及 Robin 换热边界、`h` 单参数反演、`k+h` 联合反演均已有本机证据。具体数字、过程记录与适用边界以 `EVIDENCE.md`、`EXPERIMENT_LOG.md` 和 `PINN_Robin联合反演_RA实验报告_2026-08-16.md` 为准。

2026-08-16 的 Robin 拓展保留了失败开发运行，并在正式种子开始前通过 FDM 灵敏度分析修订联合反演观测协议：`h-only` 使用 `tf=0.5`、16 个 boundary-inclusive 传感器；`k+h` 使用 `tf=2.0`、36 个同布局传感器。两组均使用固定五种子与验证温度 MSE 选模，正式结果均为 5/5 通过。随后又按冻结协议完成 `k+h` 初值敏感性 20 runs、8/32 传感器 10 runs 和 1% 噪声 5 runs；扩展矩阵共 35/35 次技术完成，完成性审计为 148/148。

## 问题定义

在矩形区域 `x ∈ [0, Lx]`、`y ∈ [0, Ly]`、`t ∈ [0, tf]` 上求解：

```text
rho * c * T_t = k * (T_xx + T_yy) + Q(x, y, t)
```

首版使用均匀初温、四边 Dirichlet 边界和局部高斯体热源。PINN 输入为 `(x, y, t)`，输出温度 `T`；网络为 `tanh` MLP。FDM 采用规则网格显式时间推进，并在求解前强制检查：

```text
alpha * dt * (1/dx^2 + 1/dy^2) <= 1/2
```

## 环境与安装

推荐 Python 3.10 或 3.11。在项目目录执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 运行顺序

```bash
python -m pytest -q
python scripts/run_fdm.py --config configs/fdm_base.yaml
python scripts/run_fdm_convergence.py --config configs/fdm_base.yaml
python scripts/run_forward.py --config configs/pinn_forward_smoke.yaml
python scripts/run_inverse.py --config configs/pinn_inverse_k_smoke.yaml
python scripts/run_mlp_baseline.py --config configs/mlp_baseline_smoke.yaml
python scripts/run_forward.py --config configs/pinn_forward.yaml
python scripts/run_mlp_baseline.py --config configs/mlp_baseline.yaml
python scripts/run_inverse.py --config configs/pinn_inverse_k.yaml
python scripts/run_ablation.py --config configs/pinn_inverse_k.yaml
python scripts/run_forward_seeds.py --config configs/pinn_forward_phased.yaml --seeds 42 123 2026
python scripts/run_inverse.py --config configs/pinn_inverse_k_init002.yaml
python scripts/run_inverse.py --config configs/pinn_inverse_k_init015.yaml
python scripts/make_report_figures.py --results results
python scripts/run_inverse_seeds.py --config configs/pinn_inverse_h_formal.yaml --seeds 7 42 123 2026 31415
python scripts/run_inverse_seeds.py --config configs/pinn_inverse_kh_formal.yaml --seeds 7 42 123 2026 31415
python scripts/summarize_inverse_extension.py --group h-only --runs <five-run-directories> --output results/metrics/pinn_inverse_h_formal_5seed
python scripts/summarize_inverse_extension.py --group k+h --runs <five-run-directories> --output results/metrics/pinn_inverse_kh_formal_5seed
python scripts/audit_robin_extension.py --root . --output results/robin_extension_completion_audit.json
python scripts/run_kh_extension_matrix.py --stages p3 p4 p5 --dry-run
python scripts/summarize_kh_extension_matrix.py --stages p3 p4 p5
python scripts/audit_kh_extension_completion.py --stages p3 p4 p5
```

新环境先运行 CPU smoke，确认 Autograd、日志、checkpoint 和评测链路，再执行正式训练。当前正式结果完整保存在 `results/`；复现时会创建新目录，不覆盖既有证据。

完整消融已在本机 CPU 上完成。复现或检查断点状态时先执行：

```bash
python scripts/run_ablation.py --config configs/pinn_inverse_k.yaml --dry-run
python scripts/run_ablation.py --config configs/pinn_inverse_k.yaml --max-runs 1
```

执行器会生成 `results/ablation_manifest.csv`，复用配置完全一致且同时存在 `summary.json` 和 `sensor_data.npz` 的合规运行，并在每组结束后更新清单。

### 本机 CPU 实测耗时参考

- 测试：约 2–3 秒；10-epoch smoke 完整命令约 5–7 秒。
- 正式 10,000-epoch PINN 正问题：约 4.6–4.8 分钟/seed。
- 正式 10,000-epoch k 反演：约 4.5–5.0 分钟/run。
- 21-run 单因素消融：顺序执行约 95–100 分钟。
- Robin `h-only` 正式 10,000 epoch：约 7 分钟/run。
- `tf=2.0`、36 传感器的 `k+h` 正式 10,000 epoch：约 6–7 分钟/run。
- `k+h` 扩展矩阵 35 个正式 run：本机顺序执行约 3 小时 50 分；不同阶段单次约 6–7 分钟。

以上来自当前 Windows、PyTorch 2.13 CPU 环境，只用于安排复现时间；其他 CPU/GPU、线程设置和软件版本会改变耗时。

## 配置与复现

YAML 记录问题定义、FDM 网格、采样点、网络、优化器、损失权重、随机种子和输出目录。每次运行会建立独立 `results/<run_id>_<timestamp>/`，保存：

- `config.yaml`：该次运行的完整配置副本；
- `environment.txt`：Python、PyTorch、CUDA、设备和 Git commit；
- `train.log`、`metrics.csv`、`summary.json`；
- `checkpoint_best.pt`、`checkpoint_last.pt`；
- `reference_fdm.npz`；
- `figures/` 下的温度场、误差、损失和反演曲线。

## 指标

正问题报告 `Relative L2`、`MAE`、`Max AE` 和最大温度误差。反问题还报告：

```text
abs(k_estimated - k_true) / abs(k_true) * 100%
```

正式结论必须使用固定协议的多个随机种子，并报告均值、标准差和失败次数。不得只保留最好运行。

## 消融协议

默认对比传感器数量 `[4, 8, 16, 32]`、噪声水平 `[0, 1%, 3%, 5%]` 和随机种子 `[42, 123, 2026]`。噪声标准差相对于温度动态范围定义。全部档位来自 YAML，训练逻辑不硬编码实验结论。

## 已知限制与失败记录

- 四边 Robin、`h-only`、`k+h`、联合初值敏感性、8/32 传感器和 1% 噪声均已形成五种子正式证据；尚未进行 3% 联合噪声、真实工业数据或三维结构验证。
- PINN 对损失权重、采样密度和输入尺度敏感；smoke 的误差不能用作简历指标。
- 真实失败案例、失败轨迹和修正过程见 `FAILURE_CASES.md`；失败运行不会进入正式统计，也不会删除。
- 数据驱动 MLP 与 PINN 的三种子公平对照已经完成；结论仅限相同 16 传感器、测试网格、网络容量和当前训练预算。
- E6 分阶段权重在当前三种子协议下改善组均值，但 PDE 终点梯度方差较大，不外推为普遍更优策略。
- 旧 `k-only` 初值实验只有 seed42；新增 `k+h` 初值实验覆盖四个单因素初值组、每组五种子，四组均 5/5 达标，但结论只覆盖已测试初值范围。
- 联合传感器实验中，32 个传感器为 5/5，8 个传感器为 4/5；1% 噪声组为 4/5。失败样本完整保留，不得表述为“对稀疏观测或噪声完全鲁棒”。

## 事实边界

项目身份固定为研究生期间 Research Assistant（RA）。只有 `EVIDENCE.md` 指向的真实配置、日志、CSV 和图表可以支持量化表述；本 README 不声明任何尚未运行的误差或参数反演成果。
