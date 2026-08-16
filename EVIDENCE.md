# EVIDENCE：简历数字与实验文件映射

## 当前证据状态

| 候选表述 | 当前状态 | 需要的直接证据 | 复现命令 |
|---|---|---|---|
| 实现二维瞬态热传导 FDM 与 PINN 原型 | **smoke 已验证** | `src/`、`tests/`、`results/pinn_forward_smoke_20260814-153610/` | `python scripts/run_forward.py --config configs/pinn_forward_smoke.yaml` |
| PINN 正问题获得 Relative L2/MAE | **三种子正式结果已验证** | 三个正问题目录、独立 best checkpoint 评测及 `results/metrics/pinn_forward_multiseed.*` | `python scripts/run_forward_seeds.py --config configs/pinn_forward.yaml --seeds 123 2026` |
| 反演热导率 k | **三种子正式结果已验证** | 三个合规反演目录、独立 checkpoint 评测和 `results/metrics/inverse_k_multiseed.*` | `python scripts/run_inverse_seeds.py --config configs/pinn_inverse_k.yaml --seeds 123 2026` |
| 分析传感器数量和噪声影响 | **21-run 单因素消融已验证** | `ablation_manifest.csv`、21 个运行目录、严格汇总表/JSON 与两张趋势图 | `python scripts/make_report_figures.py --results results` |
| Robin 边界与 `h` 单参数反演 | **五种子正式结果已验证** | Robin FDM/PINN、五个 `h-only` 目录及 `results/metrics/pinn_inverse_h_formal_5seed.*` | `python scripts/run_inverse_seeds.py --config configs/pinn_inverse_h_formal.yaml --seeds 7 42 123 2026 31415` |
| `k+h` 联合反演 | **五种子正式结果已验证** | 灵敏度筛选、失败先导、五个合规目录及 `results/metrics/pinn_inverse_kh_formal_5seed.*` | `python scripts/run_inverse_seeds.py --config configs/pinn_inverse_kh_formal.yaml --seeds 7 42 123 2026 31415` |
| `k+h` 初值、传感器与 1% 噪声稳健性 | **35-run 扩展矩阵已验证** | manifest、35 个运行目录、7 组五种子汇总及 `results/kh_extension_completion_audit.json` | `python scripts/audit_kh_extension_completion.py --stages p3 p4 p5` |

## 填写规则

1. 每个数字必须写明 `run_id`、配置路径、随机种子、代码 commit 和生成命令。
2. smoke 只证明链路可运行，不进入简历或正式结论。
3. 单次正式结果只能表述为“一次实验结果”；稳定性结论至少需要三个固定随机种子。
4. 失败运行不得删除，应计入 `failure_count`。
5. 正式实验完成后，在本文件追加具体路径和数字，不覆盖上述状态历史。

## 已验证运行

### 2026-08-14｜本机 CPU 原型验证

- 最终测试：`25 passed`，命令为 `python -m pytest -q`；其中包含带小数噪声前缀的汇总文件命名、恢复失败单独统计、分阶段权重解析、真实 RSS/计时记录，以及 E6/初始 k 配置单因素一致性测试。
- FDM 基线：`results/fdm_base_20260814-153607/`；shape=`[401, 41, 41]`，稳定性数=`0.08`。
- FDM 网格收敛：`results/fdm_convergence_20260814-153518/grid_convergence.csv`；最终中心温度的相邻网格相对变化为约 `0.584%`（21→31）和 `0.203%`（31→41）。
- PINN 正问题 smoke：`results/pinn_forward_smoke_20260814-153610/`；只证明计算图、日志、checkpoint、评测与三联图链路可运行。
- k 反演 smoke：`results/pinn_inverse_k_smoke_20260814-153819/`；只证明正参数、传感器曲线和反演曲线链路可运行，10 epoch 时未形成有效反演结论。
- 数据 MLP smoke：`results/mlp_baseline_smoke_20260814-153617/`；只证明公平对照训练入口可运行。

以上 smoke 数字不得进入简历。

### 2026-08-14｜E6 前置能力 smoke（暂停点）

- 运行：`results/pinn_forward_smoke_20260814-183730/`，10 epoch。
- 验证新增字段可落盘：训练时间=`0.0946213 s`、峰值 RSS=`317.9609 MiB`、推理时间=`0.0029391 s`、每点推理=`0.0659864 μs`；`metrics.csv` 同时记录每个 epoch 的实际 loss 权重。
- 上述效率数字仅验证记录链路，不是正式性能指标，不进入简历。
- 手册 E6 损失权重正式三种子对照与不同 `initial_k` 敏感性尚未运行；按用户要求在本次 smoke 后暂停。详细续跑点见 `EXPERIMENT_LOG.md`。
- 暂停期间仅新增并静态审计 `pinn_forward_phased*.yaml`、`pinn_inverse_k_init002.yaml` 和 `pinn_inverse_k_init015.yaml`；没有产生运行目录，不构成实验完成证据。

以上两条是当时暂停点的历史记录；实验随后恢复，E6 与初始 `k` 敏感性已完成，见下述正式证据。

### 2026-08-14｜E6 分阶段 loss 权重三种子

- 合规运行：`results/pinn_forward_phased_seed42_20260814-185631/`、`...seed123_20260814-190119/`、`...seed2026_20260814-190559/`。
- 三次 metrics 均证明 epoch 1–1000 的 PDE 权重为 0.1、epoch 1001–10000 为 1.0；IC/BC/data 始终为 10/10/0。
- best Relative L2：1.2621%、0.9526%、0.6478%；均值=`0.9542%`、样本标准差=`0.3071%`，技术失败数=`0`。
- 固定权重基线为 `1.1911%±0.2927%`；相同问题、网络、采样、epoch 和 seed 下，分阶段权重的组均值相对降低 `19.89%`。证据：`results/metrics/e6_fixed_vs_phased.json`。
- 候选本机 CPU 工程统计：训练 `282.047±3.185 s`、峰值 RSS `492.56±30.50 MiB`、推理 `0.11990±0.01171 s`、每点推理 `0.17788±0.01737 μs`。旧固定权重 runs 未记录峰值 RSS/推理计时，因此不作追溯效率对比。
- 收敛证据：`results/metrics/e6_fixed_vs_phased_convergence.csv/.png`；图使用 100-epoch 滚动中位数展示三种子 mean/std，原始逐 epoch 统计保留在 CSV。
- best checkpoint 分项加权梯度均值（fixed→phased）：PDE=`0.00772→0.02016`、IC=`0.01178→0.01039`、BC=`0.01842→0.00730`。证据：`results/metrics/e6_loss_gradient_audit.*`。候选 PDE 梯度标准差较大，且这是终点剖面而非全程梯度轨迹。
- 结论边界：仅适用于当前合成二维问题、三种子与固定预算；E6 固定/分阶段权重对照、收敛和分项梯度表现已形成证据。

### 2026-08-14｜正式正问题三种子

- 合规运行：`results/pinn_forward_20260814-154140/`、`results/pinn_forward_seed123_20260814-162114/`、`results/pinn_forward_seed2026_20260814-162603/`。
- best checkpoint Relative L2：1.3870%、1.3316%、0.8546%；均值=`1.1911%`，样本标准差=`0.2927%`，失败数=`0`。
- MAE 均值=`0.00041848`，热点位置误差三次均为 `0`。
- 汇总：`results/metrics/pinn_forward_multiseed.csv` 和 `pinn_forward_multiseed.json`。

### 2026-08-14｜PINN 与数据 MLP 三种子公平对照

- PINN：`results/pinn_forward_data_seed42_20260814-163515/`、`...seed123_20260814-164013/`、`...seed2026_20260814-164510/`。
- 数据 MLP：`results/mlp_baseline_seed42_20260814-163254/`、`...seed123_20260814-163149/`、`...seed2026_20260814-163210/`。
- 二者均使用相同 5×64 `tanh` 网络、16 个空间传感器、10,000 epoch、相同种子和测试网格；`results/metrics/pinn_vs_mlp_sensor_audit.json` 证明三对观测坐标和温度值最大差异均为 `0`。
- PINN Relative L2：均值=`1.2619%`，标准差=`0.2944%`；数据 MLP：均值=`39.0970%`，标准差=`2.5276%`；两组失败数均为 `0`。
- 固定协议下，PINN 平均 Relative L2 为数据 MLP 的约 `1/30.98`，相对降低约 `96.77%`。直接证据：`results/metrics/pinn_vs_mlp_comparison.json` 与 CSV。
- 结论边界：仅适用于当前二维合成热传导、固定传感器布局和训练预算；不外推为一般场景或生产数据结论。
- `results/mlp_baseline_20260814-154757/` 使用修正前的近边界传感器布局，已排除在公平统计之外。

### 2026-08-14｜k 反演三种子正式结果

- 合规运行：`results/pinn_inverse_k_20260814-160134/`、`results/pinn_inverse_k_seed123_20260814-160717/`、`results/pinn_inverse_k_seed2026_20260814-161213/`。
- checkpoint 选择规则：按留出的完整时间切片验证温度损失选择，不使用真实 `k` 选模。
- `k` 相对误差：0.0332%、0.8577%、1.8326%；均值=`0.9078%`，样本标准差=`0.9007%`，失败数=`0`。
- 全场 Relative L2 均值=`0.0132378`，样本标准差=`0.0022200`。
- 汇总：`results/metrics/inverse_k_multiseed.csv`、`inverse_k_multiseed.json`、`inverse_k_multiseed_trajectories.png`。

### 2026-08-14｜初始 k 敏感性（seed42 单因素）

- 初始 k=`0.02/0.05/0.15`，对应 best 估计值=`0.096800/0.100033/0.100822`，参数误差=`3.1995%/0.0332%/0.8222%`，全部满足预定 `≤5%` 恢复线。
- 三个 run 的传感器、训练/验证划分和温度观测逐字段最大差异均为 `0`；checkpoint 均按 validation temperature loss 选择，不使用真实 k 选模。
- 低初值 best epoch=9000，高/基线为 10000；高初值轨迹先过冲再回落。当前只支持“最终可恢复但路径与残留误差对初值敏感”的 seed42 单因素结论。
- 证据：`results/metrics/initial_k_sensitivity_seed42.csv/.json/.png`；单 seed 不能表述为总体初值鲁棒性。

### 2026-08-16｜Robin、h-only 与 k+h 联合反演

- Robin 数值基线：`results/pinn_forward_robin_fdm_convergence_20260816-020041/`；21/31/41/61 网格最终中心温度依次为 `0.316791/0.314951/0.314313/0.313860`。Robin PINN 正问题先导为 `results/pinn_forward_robin_20260816-020044/`，best Relative L2=`0.9599%`。
- `h-only` 正式配置：`configs/pinn_inverse_h_formal.yaml`；`tf=0.5`、16 个 boundary-inclusive 空间传感器、20 个时间片、10,000 epoch、种子 `7/42/123/2026/31415`。checkpoint 只按留出完整时间片的验证温度 MSE 选择。
- `h-only` 五个合规目录：`results/pinn_inverse_h_formal_seed7_20260816-043428/`、`...seed42_20260816-044132/`、`...seed123_20260816-044844/`、`...seed2026_20260816-045543/`、`...seed31415_20260816-050228/`。
- `h-only` best checkpoint 的 `h` 相对误差均值=`3.4808%`、样本标准差=`3.7109%`；全场 Relative L2 均值=`0.7871%`、样本标准差=`0.1762%`；按场 `≤5%`、`h≤10%` 验收为 `5/5`。直接证据：`results/metrics/pinn_inverse_h_formal_5seed.csv/.json/_trajectories.png`。
- 初始联合先导 `results/pinn_inverse_kh_dev_frozen_seed314159_20260816-051024/` 失败：验证选中的 epoch 3000 对应 `k` 误差=`9.2946%`、`h` 误差=`26.0010%`。该失败触发观测协议诊断，未启动错误协议的五正式种子。
- FDM 局部灵敏度证据：`results/metrics/kh_identifiability_design.csv/.json/.png`。从 `tf=0.5`、16 传感器改为 `tf=2.0`、36 个 boundary-inclusive 传感器后，最小奇异值由 `0.08628` 增至 `2.60435`，条件数由 `8.3106` 降至 `1.5669`，两列灵敏度绝对余弦由 `0.7937` 降至 `0.0868`。此筛选使用开发数据，发生在联合正式种子启动前。
- `k+h` 正式配置：`configs/pinn_inverse_kh_formal.yaml`；`tf=2.0`、36 个 boundary-inclusive 空间传感器、20 个时间片、10,000 epoch，正式种子与验收线预先冻结。
- `k+h` 五个合规目录：`results/pinn_inverse_kh_formal_seed7_20260816-052638/`、`...seed42_20260816-053317/`、`...seed123_20260816-053954/`、`...seed2026_20260816-054631/`、`...seed31415_20260816-055309/`。
- `k+h` best checkpoint 的 `k` 相对误差均值=`0.4852%`、样本标准差=`0.1764%`；`h` 相对误差均值=`7.4995%`、样本标准差=`0.8659%`；全场 Relative L2 均值=`0.4513%`、样本标准差=`0.0743%`。按场 `≤5%`、`k≤5%`、`h≤10%` 联合验收为 `5/5`。直接证据：`results/metrics/pinn_inverse_kh_formal_5seed.csv/.json/_trajectories.png`。
- 旧 `k-only` 当前代码兼容性 smoke：`results/pinn_inverse_k_smoke_20260816-060718/`；10 epoch 只证明隐式 `k-only` 配置仍可运行，metrics/summary 未误注册 `h`，不作为参数精度结果。
- 完成审计：`python scripts/audit_robin_extension.py --root . --output results/robin_extension_completion_audit.json`，结果 `137/137 checks passed`。审计覆盖固定种子、配置一致性、必需产物、空间传感器数、完整时间片隔离、验证 MSE 最小点与 best checkpoint 一致性、best/last checkpoint 完整性、预注册阈值、均值/样本标准差重算、失败证据、旧 `k-only` 兼容性与报告文件。
- 结论边界：以上为无噪声、二维无量纲合成热传导算例；更长观测窗和更多传感器属于联合可辨识性设计的一部分，不能与 16 传感器 `h-only` 结果解释为同一难度，也不能外推为真实芯片或工业设备精度。

### 2026-08-16｜k+h 联合反演扩展矩阵（35 runs）

- 固定协议：沿用 `configs/pinn_inverse_kh_formal.yaml` 的 `tf=2.0`、36 个 boundary-inclusive 传感器、10,000 epoch、验证温度 MSE checkpoint 与种子 `7/42/123/2026/31415`；每个初值组仅改变一个初始参数，传感器组仅改变空间传感器数，噪声组仅加入 1% 相对动态范围噪声。
- 初值敏感性新增 4 组、20 runs。`k0=0.02/0.15`、`h0=0.04/0.30` 四组成功率均为 `5/5`；全场 Relative L2 均值依次为 `0.4547%/0.4261%/0.4375%/0.4252%`，`k` 误差均值为 `0.5239%/0.5704%/0.5516%/0.4559%`，`h` 误差均值为 `7.2682%/8.0313%/8.0306%/6.7167%`。只支持“在已测试初值范围内稳定恢复”，不外推到任意初值。
- 传感器数量新增 2 组、10 runs。36 传感器基准为 `5/5`，全场/`k`/`h` 均值为 `0.4513%/0.4852%/7.4995%`；32 传感器为 `5/5`，对应 `0.4651%/0.5845%/7.9364%`；8 传感器为 `4/5`，对应 `1.0156%/0.9944%/8.7548%`。8 传感器 seed 7 的 best checkpoint 因 `h` 误差 `11.8661%` 未通过 `≤10%` 阈值，技术运行本身成功。
- 1% 噪声组 5 runs 技术完成 `5/5`、指标通过 `4/5`；全场 Relative L2=`1.2910%±0.1021%`，`k` 误差=`2.2367%±0.8930%`，`h` 误差=`8.6934%±2.0721%`。seed 7 的 best checkpoint 为全场 `1.3234%`、`k=3.5250%`、`h=12.0579%`，仅因 `h` 超阈值判失败。
- 直接证据：`results/manifests/kh_extension_matrix.csv`、`results/metrics/kh_extension_matrix.csv/.json`、各 `kh_extension_*_5seed.csv/.json/_trajectories.png`，以及 `kh_extension_p3/p4/p5_comparison.csv/.png`。
- 配置审计：`results/kh_extension_config_audit.json`，`7/7` 通过；完成性审计：`python scripts/audit_kh_extension_completion.py --stages p3 p4 p5`，结果 `148/148 checks passed`。审计覆盖 35 个 run 的配置、必需产物、best 指标、checkpoint/轨迹以及 7 组汇总。
- 结论边界：全部数据仍来自二维无量纲合成算例；1% 为合成独立噪声，不能代表真实传感器偏置、漂移、相关噪声或工业芯片精度。3% 联合噪声尚未运行，不能声称已得到完整噪声趋势。

### 真实失败与修正边界

- `results/pinn_inverse_k_20260814-154835/` 曾使用真实 `k` 误差选择 checkpoint，存在选模信息泄漏，禁止纳入正式汇总。
- `results/pinn_inverse_k_20260814-155510/` 改用验证温度选模后仍得到约 22.4% 的 `k` 误差，暴露原传感器过度贴近边界、固定物理点导致的可辨识性问题。
- 修正仅包括内部 15%–85% 均匀传感器覆盖、验证时间切片和每 100 epoch 重采样物理点；旧失败运行完整保留。
- 传感器数量和噪声两类完整消融已经运行；量化结论仅限当前合成数据、固定传感器布局、三随机种子和固定训练预算。
- 消融采用手册对应的单因素协议：噪声固定为 0 比较 4/8/16/32 个传感器；传感器固定为 16 比较 0/1%/3%/5% 噪声。合计 21 个唯一运行，而不是不必要的 48 组笛卡尔积。
- `results/ablation_manifest.csv` 已审计为 21 组完成、0 组待运行；执行器支持 `--dry-run`、`--max-runs` 和断点复用。
- 4 传感器、0 噪声：`k` 误差为 0.393%、12.694%、19.236%，均值=`10.774%`、标准差=`9.567%`。按事先固定的 `≤5%` 参数恢复验收线，成功 1 次、恢复失败 2 次；技术执行失败数为 0。证据：`results/metrics/ablation_sensor4_noise0.json`。
- 8 传感器、0 噪声：`k` 误差均值=`1.211%`、标准差=`0.425%`，成功 3 次、恢复失败 0 次；技术执行失败数为 0。合规运行目录为 `results/inverse_k_s8_n0.000_seed42_20260814-171255/`、`...seed123_20260814-171729/`、`...seed2026_20260814-172201/`，汇总证据为 `results/metrics/ablation_sensor8_noise0.json`。
- 16 传感器、0 噪声：均值=`0.908%`、标准差=`0.901%`，成功 3 次、恢复失败 0 次。
- 32 传感器、0 噪声：`k` 误差均值=`0.779%`、标准差=`0.370%`，成功 3 次、恢复失败 0 次，技术执行失败数为 0；全场 Relative L2 均值=`1.067%`、标准差=`0.159%`。三个运行均审计为 32 个唯一空间点×20 个时间点、噪声 0。证据：`results/metrics/ablation_sensor32_noise0.json`。
- 传感器数量结论：4 个传感器时误差与方差显著较高；8、16、32 个传感器均为 3/3 成功，组均值继续下降但幅度较小。仅可表述为当前固定协议下的稀疏观测可辨识性与收益递减现象。
- 16 传感器、1% 噪声：`k` 误差均值=`4.179%`、标准差=`2.343%`；虽然组均值低于 5%，逐次验收仅成功 1 次、恢复失败 2 次，技术执行失败数为 0。证据：`results/metrics/ablation_sensor16_noise0.01.json`。3%/5% 噪声档完成前不形成完整抗噪趋势结论。
- 16 传感器、3% 噪声：`k` 误差均值=`11.052%`、标准差=`9.003%`，逐次验收成功 0 次、恢复失败 3 次，技术执行失败数为 0；全场 Relative L2 均值=`6.001%`、标准差=`2.389%`。证据：`results/metrics/ablation_sensor16_noise0.03.json`。5% 噪声档完成前不形成完整抗噪趋势结论。
- 16 传感器、5% 噪声：`k` 误差均值=`11.964%`、标准差=`11.766%`，逐次验收成功 1 次、恢复失败 2 次，技术执行失败数为 0；全场 Relative L2 均值=`7.386%`、标准差=`0.586%`。证据：`results/metrics/ablation_sensor16_noise0.05.json`。
- 当前噪声消融支持“噪声增大时组均值误差和场误差总体恶化”的有限结论，但三种子成功率为 3/3、1/3、0/3、1/3，并非严格单调；高方差与小样本限制必须同时披露，不得声称稳定的单调规律。
- 严格总表：`results/experiment_summary.csv`（21 行）；跨组汇总：`results/ablation_summary.json`、`ablation_sensor_summary.csv`、`ablation_noise_summary.csv`；视觉证据：`results/figures/ablation_sensor_count.png` 和 `ablation_noise_level.png`。汇总器只读取 manifest 合规 run 的 `best` section，不扫描 smoke 或旧失败目录。
