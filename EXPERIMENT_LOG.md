# 实验迭代日志

## 2026-08-14｜消融收尾与 E6 前置能力迭代

### 本轮完成

- 完成手册 E0–E5 的正式证据：FDM、PINN 正问题、同观测数据 MLP、`k` 反演、传感器数量消融和噪声消融。
- `results/ablation_manifest.csv` 已审计为 21/21 完成；严格总表为 `results/experiment_summary.csv`。
- 修复带小数噪声前缀被 `Path.with_suffix()` 截断的问题，并恢复零噪声汇总。
- 将消融报告脚本改为只读取 manifest 合规 run 的 `best` checkpoint 指标，不混入 smoke 或旧失败目录。
- 新增配置化 `loss_weight_schedule` 解析、训练峰值 RSS、推理耗时和每点推理耗时记录。

### 本轮验证

- 命令：`python -m pytest -q`；结果：`17 passed`。
- 命令：`python scripts/run_forward.py --config configs/pinn_forward_smoke.yaml`。
- smoke 目录：`results/pinn_forward_smoke_20260814-183730/`。
- 实测工程字段：训练时间 `0.0946213 s`、训练峰值 RSS `317.9609 MiB`、全 FDM 网格推理时间 `0.0029391 s`、每点推理 `0.0659864 μs`。
- `metrics.csv` 已包含 `weight_pde/weight_ic/weight_bc/weight_data`，证明实际 epoch 权重可审计。

以上性能数字来自 10-epoch smoke，仅证明记录链路正确，不进入正式结果或简历。

### 用户要求后的暂停点

- 暂停时间：完成上述 smoke 与记录后。
- 未启动任何新的 10,000-epoch 正式实验。
- 手册 E6“损失权重固定 vs 分阶段/自适应”仍待正式三种子运行。
- 初始 `k` 敏感性目前只有正式基线 `initial_k=0.05`；`0.02` 与 `0.15` 等对照仍待运行。
- 新增效率字段只在本轮之后的新 run 中存在；旧正式 run 的训练耗时仍可用，但峰值 RSS/推理耗时不可追溯补写。

### 恢复实验时的第一步

暂停期间仅完成了配置准备和静态测试，没有运行实验：

- `configs/pinn_forward_phased.yaml`：正式 E6 分阶段权重配置；除 `run_id` 和 schedule 外与固定权重基线一致。
- `configs/pinn_forward_phased_smoke.yaml`：10 epoch 权重切换 smoke 配置，尚未运行。
- `configs/pinn_inverse_k_init002.yaml` 与 `pinn_inverse_k_init015.yaml`：不同初始 `k` 的敏感性配置，尚未运行。
- `tests/test_protocol_configs.py` 验证单因素差异和配置无本机绝对路径；当前测试结果为 `20 passed`。

恢复实验时：

1. 先运行 `pinn_forward_phased_smoke.yaml`，核对 epoch 1–5 的 `weight_pde=0.1`、epoch 6–10 的 `weight_pde=1.0`。
2. 用 seed 42/123/2026 运行 `pinn_forward_phased.yaml`，与现有固定权重三种子同口径比较。
3. 用两个初始 `k` 配置至少先在 seed 42 做敏感性对照。
4. 汇总 E6、初值敏感性和正式效率字段，再执行完整交付审计。

## 2026-08-14｜E6 分阶段权重实验恢复

### E6-S0｜schedule smoke

- 状态：已完成并验收。
- 目的：验证训练器实际按配置切换 loss 权重，并同时保留 RSS/推理计时字段。
- 唯一协议变化：相对普通 forward smoke，`weight_pde` 在 epoch 1–5 为 0.1、epoch 6–10 为 1.0；其他 smoke 问题、采样、网络和 seed 保持一致。
- 配置：`configs/pinn_forward_phased_smoke.yaml`。
- 命令：`python scripts/run_forward.py --config configs/pinn_forward_phased_smoke.yaml`。
- 验收：run 目录完整；`metrics.csv` 的权重切换与配置一致；`summary.json` 包含训练时间、峰值 RSS、推理耗时与每点耗时。
- run：`results/pinn_forward_phased_smoke_20260814-185552/`。
- 权重审计：epoch 1–5 的 `weight_pde=0.1`，epoch 6–10 的 `weight_pde=1.0`；IC/BC/data 权重全程为 10/10/0。
- 工程字段：训练 `0.1761702 s`、峰值 RSS `317.0352 MiB`、推理 `0.0028671 s`、每点 `0.0643699 μs`。
- smoke Relative L2=`1.08765`，仅证明短链路，不作为 E6 科学结论。

### E6-F1｜分阶段权重正式三种子

- 状态：已完成并关闭 E6。
- 研究问题：前 1,000 epoch 降低 PDE 权重、随后恢复固定权重，是否改变正式正问题的收敛和测试误差。
- 固定项：二维问题、FDM 网格、Nf/Nic/Nbc、5×64 tanh 网络、Adam、学习率、10,000 epoch、评测间隔与 seed `[42,123,2026]`。
- 唯一变量：固定基线全程 `pde/ic/bc/data=1/10/10/0`；候选在 epoch 1–1000 使用 `0.1/10/10/0`，epoch 1001–10000 恢复 `1/10/10/0`。
- 配置：`configs/pinn_forward_phased.yaml`。
- 命令：`python scripts/run_forward_seeds.py --config configs/pinn_forward_phased.yaml --seeds 42 123 2026`。
- 预定统计：best Relative L2、MAE、Max AE、热点位置误差、training_seconds、峰值 RSS、推理时间；报告 mean、sample std、failure_count，不删除失败 seed。
- runs：`pinn_forward_phased_seed42_20260814-185631`、`...seed123_20260814-190119`、`...seed2026_20260814-190559`。
- 正式权重审计：三次 run 的 epoch 1000 均为 `weight_pde=0.1`，epoch 1001 均切换为 `weight_pde=1.0`；其余权重保持 10/10/0。
- best Relative L2：`1.2621%`、`0.9526%`、`0.6478%`；均值=`0.9542%`、样本标准差=`0.3071%`，技术失败数=`0`。
- best MAE 均值=`0.00034913`；Max AE 均值=`0.00356844`；热点位置误差三次均为 `0`。
- 候选本机 CPU 工程统计：训练时间=`282.047±3.185 s`、峰值 RSS=`492.56±30.50 MiB`、推理时间=`0.11990±0.01171 s`、每点推理=`0.17788±0.01737 μs`。
- 与固定权重基线对比：固定权重 Relative L2=`1.1911%±0.2927%`，分阶段权重=`0.9542%±0.3071%`；候选组均值相对降低=`19.89%`。该结论仅限当前合成热传导、三种子、相同训练预算。
- 证据：`results/metrics/pinn_forward_phased_multiseed.*`、`pinn_forward_phased_final_multiseed.*`、`e6_fixed_vs_phased.*`。
- 收敛证据：`results/metrics/e6_fixed_vs_phased_convergence.csv/.png`；CSV 保留逐 epoch 三种子 mean/std，图采用 100-epoch 滚动中位数仅用于可读展示，垂线为 epoch 1000 权重切换。
- 梯度证据：`results/metrics/e6_loss_gradient_audit.csv/.json/.png`；在各组 best checkpoint、按保存配置与 seed 重生成的训练配点上计算分项参数梯度 L2 范数。
- best checkpoint 加权梯度均值（fixed→phased）：PDE `0.00772→0.02016`、IC `0.01178→0.01039`、BC `0.01842→0.00730`。PDE 候选标准差 `0.03020` 较大，说明终点梯度剖面跨 seed 不稳定；该审计不代表训练全程梯度轨迹。
- 测试：`23 passed`；两张 E6 图均完成视觉检查。

## 2026-08-14｜初始 k 敏感性实验

### IK-S1｜seed42 单因素初值对照

- 状态：已完成并验收。
- 研究问题：在相同数据、seed、网络、训练预算和验证选模规则下，初始热导率是否影响最终恢复参数。
- 基线：`initial_k=0.05`，已有 run `results/pinn_inverse_k_20260814-160134/`。
- 候选：`initial_k=0.02` 与 `0.15`，配置分别为 `configs/pinn_inverse_k_init002.yaml`、`pinn_inverse_k_init015.yaml`。
- 固定项：seed42、16 传感器、零噪声、相同 FDM 真值、5×64 tanh、10,000 epoch、每 100 epoch 重采样、validation temperature loss 选 best checkpoint。
- 命令：分别执行 `python scripts/run_inverse.py --config <candidate.yaml>`。
- 预定统计：best estimated k、k relative error、validation data loss、全场 Relative L2、训练时间、峰值 RSS、推理耗时；不使用真实 k 选模。
- `initial_k=0.02` 已完成：run=`results/pinn_inverse_k_init002_20260814-191648/`；best epoch=`9000`，estimated k=`0.09680046`，k 误差=`3.1995%`，validation data loss=`4.4315e-08`，全场 Relative L2=`1.2260%`。
- `initial_k=0.02` 工程记录：训练 `284.789 s`、峰值 RSS `458.41 MiB`、推理 `0.10764 s`、每点 `0.15969 μs`。
- 阶段判断：按预定 `≤5%` 验收线恢复成功；须待 `0.15` 完成及传感器协议审计后形成初值敏感性结论。
- `initial_k=0.15` 已完成：run=`results/pinn_inverse_k_init015_20260814-192207/`；best epoch=`10000`，estimated k=`0.10082216`，k 误差=`0.8222%`，validation data loss=`5.1411e-08`，全场 Relative L2=`1.7497%`。
- `initial_k=0.15` 工程记录：训练 `272.881 s`、峰值 RSS `454.70 MiB`、推理 `0.10960 s`。
- 协议审计：0.02/0.05/0.15 三个 run 的 `all/train/validation` points 与 temperature 数组逐字段最大差异均为 `0`；功能配置除 initial_k/run metadata 外一致。
- 三初值 best 参数误差依次为 `3.1995%`、`0.0332%`、`0.8222%`，均满足 `≤5%`；低初值恢复更慢且误差较高，高初值轨迹先过冲至约 0.23 后回落。
- 结论边界：在本 seed42、16 传感器、零噪声协议下最终参数均可恢复，但优化路径、best epoch 和残留误差对初值敏感；单 seed 对照不能外推为总体鲁棒性。
- 证据：`results/metrics/initial_k_sensitivity_seed42.csv/.json/.png`；轨迹图已视觉检查。
- 测试：`24 passed`。

## 2026-08-14｜最终可复现性 smoke

- 状态：已完成并验收。
- 目的：在项目已初始化独立 Git 后，验证 `environment.txt` 能记录真实 commit 及 Python/PyTorch/NumPy/SciPy/Matplotlib/Pandas/PyYAML/psutil 版本。
- 配置：`configs/pinn_forward_smoke.yaml`，10 epoch CPU。
- 命令：`python scripts/run_forward.py --config configs/pinn_forward_smoke.yaml`。
- 边界：只验证可复现性元数据和工程链路，不更新正式科学指标。
- 历史限制：此前所有正式 run 生成时项目尚未初始化 Git，`environment.txt` 中为 `not-a-git-repository`；该事实不能追溯修改，正式配置、日志、checkpoint 和结果仍原样保留。
- run：`results/pinn_forward_smoke_20260814-193205/`。
- 验收：`environment.txt` 记录真实 commit `95c53e3ce21a83c1f909f4e74a00febf2166f08f`，以及 Python 3.12.13、PyTorch 2.13 CPU、NumPy 2.5.2、SciPy 1.18、Matplotlib 3.11.1、Pandas 2.3.3、PyYAML 6.0.3、psutil 7.2.2。

## 2026-08-14｜最终交付审计与暂停

- 全量测试：`python -m pytest -q`，结果 `25 passed`。
- 自动审计：`python scripts/audit_completion.py --root . --output results/completion_audit.json`，结果 `11/11 passed`。
- 覆盖范围：项目文件、无绝对路径配置、FDM/网格收敛、正式运行产物、公平观测协议、21-run 消融、E6 收敛与梯度、初始 `k` 敏感性、真实失败案例、环境与 Git、汇总图。
- 历史限制：早期正式 run 的 Git 字段不可追溯补写；最终 smoke 已证明当前记录链路可记录真实 commit。
- 状态：本次迭代完成后按用户要求暂停实验；未启动新的训练任务。

## 2026-08-16｜Robin 与联合反演正式迭代

### 完成内容

- 实现并测试 Robin FDM/PINN 边界、`h-only` 与 `k+h` 通用正参数反演、独立网络/参数学习率、boundary-inclusive 传感器布局和联合汇总审计脚本。
- Robin FDM 网格收敛、Robin 正问题先导、`h-only` 五正式种子和 `k+h` 五正式种子均完成。
- `h-only` 正式组：5/5 通过；`h` 误差 `3.4808%±3.7109%`，全场 Relative L2 `0.7871%±0.1762%`。
- `k+h` 正式组：5/5 通过；`k` 误差 `0.4852%±0.1764%`，`h` 误差 `7.4995%±0.8659%`，全场 Relative L2 `0.4513%±0.0743%`。

### 阶段闸门与协议修订

- 原始短时间窗 `h-only` 和多组开发候选失败，证明温度场拟合良好不等于边界参数可辨识；失败目录均保留。
- `h-only` 在正式运行前冻结为 `tf=0.5`、16 boundary-inclusive 传感器、10k epoch、data/BC 权重 `1000/100`。
- 沿用该协议的 `k+h` 开发先导失败，故未直接烧五正式种子。FDM 灵敏度筛选后，在正式运行前将联合协议修订为 `tf=2.0`、36 boundary-inclusive 传感器；开发 seed 通过后冻结。
- 两组正式 checkpoint 均只按留出完整时间片的验证温度 MSE 选择；真实参数误差只用于事后验收。

### 收尾状态

- 严格汇总：`results/metrics/pinn_inverse_h_formal_5seed.*` 与 `results/metrics/pinn_inverse_kh_formal_5seed.*`。
- 可辨识性分析：`results/metrics/h_identifiability_screen_v2.*`、`results/metrics/kh_identifiability_design.*`。
- 当前代码下补跑旧 `k-only` 兼容性 smoke：`results/pinn_inverse_k_smoke_20260816-060718/`，验证隐式目标配置与输出 schema 兼容；smoke 数字不进入正式结论。
- 要求级完成审计：`results/robin_extension_completion_audit.json`，`137/137 checks passed`。
- 该阶段结束时停止继续训练；后续扩展已在同日恢复并完成，见下一节。

## 2026-08-16｜五小时 k+h 扩展矩阵

### 执行范围

- H0：34 项测试、Robin 既有审计 `137/137`、7 个扩展配置审计 `7/7`，并完成 10 epoch 开发 smoke。
- P3：四个单因素初值组 `k0=0.02/0.15`、`h0=0.04/0.30`，每组五种子，共 20 runs。
- P4：8 与 32 个空间传感器，零噪声，每组五种子，共 10 runs；36 传感器复用正式基准。
- P5：36 个传感器、1% 相对动态范围噪声，五种子，共 5 runs。
- 正式训练总计 35/35 次技术完成，未因结果好坏更改训练预算、种子或验收阈值。

### 结果与失败样本

- P3 四组均 `5/5` 通过；全场 Relative L2 组均值为 `0.4252%–0.4547%`，`k` 误差为 `0.4559%–0.5704%`，`h` 误差为 `6.7167%–8.0313%`。
- P4 的 32 传感器组 `5/5` 通过；8 传感器组 `4/5`，seed 7 因 best checkpoint 的 `h=11.8661%` 超过 10%线判失败。稀疏观测下全场误差和方差均上升。
- P5 的 1% 噪声组 `4/5`；全场 Relative L2=`1.2910%±0.1021%`，`k=2.2367%±0.8930%`，`h=8.6934%±2.0721%`。seed 7 因 `h=12.0579%` 判失败。
- 两个失败均为指标恢复失败，不是技术执行失败；目录、日志、checkpoint 和指标均保留。

### 收尾状态

- 统一 manifest：`results/manifests/kh_extension_matrix.csv`。
- 严格汇总：`results/metrics/kh_extension_matrix.csv/.json`，以及 7 组五种子统计与 P3/P4/P5 对比图。
- 完成性审计：`results/kh_extension_completion_audit.json`，`148/148 checks passed`。
- 当前不继续启动 3% 联合噪声；应先基于 1% 的 4/5 和 h 高方差分析传感器时间覆盖、噪声模型与参数相关性。
