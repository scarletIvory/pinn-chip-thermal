# 项目完成度审计

审计日期：2026-08-14

## 结论

《PINN二维瞬态热传导项目实施手册_2026-08-14》范围内的实现、正式实验、消融、证据映射和复现材料已经完成。本机全量测试为 `25 passed`；自动审计为 `11/11 passed`，机器可读结果位于 `results/completion_audit.json`。按用户要求，审计结束后暂停实验。

## 逐项结果

| 审计项 | 状态 | 主要证据 |
|---|---|---|
| 项目结构与依赖 | 通过 | `README.md`、`requirements.txt`、`configs/`、`src/`、`scripts/`、`tests/` |
| 配置可移植性 | 通过 | `configs/*.yaml` 不含本机绝对路径 |
| FDM 基线与网格收敛 | 通过 | `results/fdm_base_20260814-153607/`、`results/fdm_convergence_20260814-153518/` |
| PINN 正问题 | 通过 | 三种子正式 run 与 `results/metrics/pinn_forward_multiseed.*` |
| PINN 与 MLP 公平对照 | 通过 | `results/metrics/pinn_vs_mlp_sensor_audit.json` 证明观测最大差异为 0 |
| k 单参数反演 | 通过 | 三种子正式 run 与 `results/metrics/inverse_k_multiseed.*` |
| 传感器/噪声消融 | 通过 | `results/ablation_manifest.csv` 中 21/21 完成；严格总表 21 行 |
| E6 权重对照 | 通过 | 三种子结果、收敛 CSV/图与 best checkpoint 梯度审计 |
| 初始 k 敏感性 | 通过 | seed42 下 0.02/0.05/0.15 单因素对照及协议审计 |
| 失败案例 | 通过 | `FAILURE_CASES.md` 与保留的失败轨迹图 |
| 环境与版本记录 | 通过 | 最终 smoke 的 `environment.txt` 含真实 Git commit 和依赖版本 |
| 自动测试与审计 | 通过 | `25 passed`；`results/completion_audit.json` 为 11/11 |
| 实验过程与数字映射 | 通过 | `EXPERIMENT_LOG.md`、`EVIDENCE.md`、原始日志/CSV/checkpoint/生成脚本 |

## 明示限制

- 结论仅覆盖当前二维合成热传导问题、固定网络与训练预算，不代表真实工业数据或其他 PDE。
- 当前仅反演热导率 `k`，未完成 `h` 或多参数联合反演，也没有 COMSOL/ANSYS 对照。
- 初始 `k` 敏感性只有 seed42，不能表述为总体初值鲁棒性。
- E6 分阶段权重只在当前三种子协议下改善组均值，PDE 终点梯度方差较大，不能外推为普遍优越策略。
- 正式 run 创建时项目尚未初始化 Git，其 `environment.txt` 中的 `not-a-git-repository` 是历史事实；最终 smoke 已验证当前版本可记录真实 commit，旧文件未追溯改写。

## 暂停状态

本次迭代已收尾，没有在运行中的训练进程。后续若扩展多参数反演、真实数据或 GPU 复现，应使用新配置和新 run_id，不覆盖本轮证据。
