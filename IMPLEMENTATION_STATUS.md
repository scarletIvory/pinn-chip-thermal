# 实施状态与复现检查点

更新时间：2026-08-14

## 已完成并有证据

- [x] 项目隔离环境与 `requirements.txt`。
- [x] YAML 配置覆盖问题、FDM、采样、网络、训练、输出和消融协议。
- [x] 显式二维 FDM、稳定性拒绝、常量/Gaussian 热源和基础边界处理。
- [x] 常量解析场、对称性、shape、初边值和不稳定网格测试。
- [x] 21/31/41 网格收敛 CSV 和图。
- [x] `tanh` MLP、输入缩放、一阶/二阶 Autograd 与解析导数测试。
- [x] PDE/IC/BC/data 分项损失、正问题训练、评测与 best/last checkpoint。
- [x] 热导率 `k` 的 `softplus` 正参数化、反演轨迹和传感器曲线。
- [x] 相同网络容量和传感器数据的数据驱动 MLP 对照入口。
- [x] 传感器数量、噪声水平和随机种子的配置化消融入口；失败运行不覆盖。
- [x] Relative L2、MAE、Max AE、最大温度和热点位置误差。
- [x] 运行配置、环境、日志、CSV、summary、参考 FDM、图表和 checkpoint 留存。
- [x] PowerShell/Bash 一键 smoke；本机最终 25 项测试通过。
- [x] 正式 PINN 正问题 seed 42、123、2026 三种子复现。
- [x] PINN 与数据 MLP 使用完全相同观测点的三种子公平对照及协议审计。
- [x] `k` 反演 seed 42、123、2026 三次验证选模复现及均值/标准差/失败数汇总。
- [x] 真实失败案例、信息泄漏修正和传感器可辨识性修正记录。

## 已运行但只能作为 smoke

- PINN 正问题：`results/pinn_forward_smoke_20260814-153610/`。
- k 反演：`results/pinn_inverse_k_smoke_20260814-153819/`。
- 数据 MLP：`results/mlp_baseline_smoke_20260814-153617/`。

这些运行均只有 10 epoch，只证明工程链路可运行；其中 PINN 场误差较大、k 未从初值稳定恢复，是明确的欠训练现象，不得用于简历成果。

## 正式实施清单

- [x] 运行 `configs/pinn_forward.yaml` 正式正问题三个随机种子。
- [x] 运行 `configs/mlp_baseline.yaml` 与 `configs/pinn_forward_data.yaml`，完成三种子固定协议公平比较。
- [x] 完成 `configs/pinn_inverse_k.yaml` 的三个固定随机种子。
- [x] 完成传感器数量 `[4, 8, 16, 32]` 和噪声 `[0, 1%, 3%, 5%]` 的 21-run 单因素三种子消融。
- [x] 完成手册 E6 固定权重与分阶段权重的正式三种子对照、收敛图和 best checkpoint 分项梯度审计。
- [x] 完成 seed42 下 `initial_k=0.02/0.05/0.15` 的单因素参数反演敏感性记录与协议审计。
- [x] 汇总 k 反演 mean、std、failure_count，并审查多种子轨迹图。
- [x] 选择真实失败运行，记录原因、修改和复现实验。
- [x] 将全部正式数字、运行路径、成功/失败数和结论边界逐项写入 `EVIDENCE.md`。

## 推荐复现顺序

1. 在 GPU 机器重新创建 `.venv`，不要复制当前虚拟环境。
2. 执行 `python -m pytest -q` 和 `scripts/run_smoke.ps1`。
3. 正式正问题先运行一个 seed，并根据训练时间决定是否调整点数/epoch；所有调整保存在新 YAML 中。
4. 正问题收敛后再运行 k 反演，最后按 manifest 断点复现完整消融。
5. 运行 `python scripts/make_report_figures.py --results results` 并更新证据文件。

消融采用单因素协议，共 21 个唯一运行。`results/ablation_manifest.csv` 已审计为 21 组完成、0 组待运行。传感器零噪声档的恢复成功数依次为 1/3、3/3、3/3、3/3；16 传感器的 0%/1%/3%/5% 噪声档依次为 3/3、1/3、0/3、1/3。严格总表、趋势图、均值/标准差和结论边界见 `EVIDENCE.md`。

## 当前完成与暂停状态

手册范围内的 E0–E6、初始 `k` 敏感性、失败案例和可复现性 smoke 均已完成。最终测试为 25 项通过；`scripts/audit_completion.py` 的 11 项自动审计全部通过，结果写入 `results/completion_audit.json`。实验过程、run_id、命令、指标和结论边界见 `EXPERIMENT_LOG.md` 与 `EVIDENCE.md`。

按用户要求，完成本次迭代后暂停实验：当前无训练进程，不再启动新的正式或 smoke 运行。历史正式运行是在项目初始化 Git 前生成，因此其 `environment.txt` 保留 `not-a-git-repository`；最终可复现性 smoke 已记录真实 commit，旧证据不追溯改写。
