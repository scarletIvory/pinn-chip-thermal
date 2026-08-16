# PINN 二维瞬态热传导项目拓展实施方案

> 制定日期：2026-08-15  
> 项目身份：研究生期间 Research Assistant（RA）项目  
> 当前状态：**P0–P5 已完成并形成正式证据；P6 文档固化已完成，P7 工程展示待选做**  
> 适用仓库：`D:\project\ai\pinn-chip-thermal\`

## 1. 实施结论

本轮采用以下主路线：

```text
保持现有 k-only 证据链不变
  → Robin 对流换热边界
  → 已知 k、反演 h
  → k+h 联合反演
  → 初值敏感性与精选传感器/噪声实验
  → FastAPI + Three.js 数字孪生展示
  → 可选：多工况参数化 PINN
```

不把 3D PINN、热流固耦合、FNO/DeepONet 或大规模超参数搜索放入本轮必做范围。它们的开发与计算成本高于当前求职收益。

## 2. 目标与非目标

### 2.1 必须完成

1. 在 FDM 和 PINN 中使用一致的 Robin 边界定义。
2. 保持现有 Dirichlet、Neumann/adiabatic 和 `k` 单参数实验可复现。
3. 完成已知 `k` 时的 `h` 单参数反演。
4. 完成 `k+h` 联合反演，并分别报告两个参数的误差。
5. checkpoint 只按留出时间切片的验证温度损失选择，不使用真实 `k` 或 `h`。
6. 正式实验使用多随机种子，保留全部成功和失败运行。
7. 形成配置、日志、checkpoint、CSV、图表、失败案例和 `EVIDENCE.md` 证据映射。

### 2.2 本轮不做

- 不改写或覆盖 2026-08-14 已形成的正式结果。
- 不为了增加运行数量而做无假设的大规模网格搜索。
- 不在联合反演基线失败时继续跑噪声消融。
- 不把合成二维结果外推成真实设备或工业工况结论。
- 不在本轮直接加入 3D、多物理场或神经算子。

## 3. 物理问题定义

内部控制方程保持不变：

```text
rho * c * T_t = k * (T_xx + T_yy) + Q(x, y, t)
```

新增 Robin 边界：

```text
-k * dT/dn = h * (T - T_inf)
```

其中：

- `k`：热导率；
- `h`：对流换热系数；
- `T_inf`：环境温度；
- `n`：边界外法向方向。

实现时必须区分四条边的外法向符号：

| 边界 | 外法向温度梯度 |
|---|---|
| left | `-T_x` |
| right | `+T_x` |
| bottom | `-T_y` |
| top | `+T_y` |

PINN 边界残差统一写为：

```text
r_robin = -k * dT/dn - h * (T - T_inf)
```

FDM 一阶离散边界值可写为：

```text
T_boundary = (k * T_adjacent + h * delta * T_inf) / (k + h * delta)
```

其中 `delta` 为对应方向的网格间距。正式使用前必须通过极限行为测试：`h=0` 应退化为绝热边界；`h` 很大时边界温度应接近 `T_inf`。

## 4. 代码实施清单

### 4.1 边界条件与物理残差

修改文件：

- `src/fdm_solver.py`
- `src/losses.py`
- 必要时新增 `src/boundary_conditions.py`

任务：

1. 给 FDM `_apply_boundary` 增加 `type: robin`。
2. 给 PINN `boundary_loss` 增加 Robin 残差。
3. 重构 `boundary_loss`，允许显式传入当前 `k_value`、`h_value`，避免联合反演时错误读取配置中的真实参数。
4. 修正并测试四条边的外法向符号；不得沿用“左右边使用相同 `T_x`”的简化写法。
5. 对角点采用确定且可测试的处理规则，例如相邻两边更新值取平均；FDM 和测试中保持一致。

### 4.2 参数注册与训练器

保留现有 `src/train_inverse.py` 的 `k-only` 行为。新增或重构时必须向后兼容：

- 推荐新增 `src/train_inverse_parameters.py`；
- 新增 `scripts/run_inverse_parameters.py`；
- 复用现有 `PositiveParameter`，分别注册正参数 `k` 和 `h`；
- 支持配置 `inverse.targets: [h]` 与 `inverse.targets: [k, h]`；
- optimizer 只接收模型权重和配置中声明的待反演参数；
- 已知参数保持常量，不得意外参与训练。

训练日志每个评估周期至少记录：

```text
epoch, total_loss, pde_loss, ic_loss, bc_loss, data_loss,
validation_temperature_mse, learned_k, learned_h, learning_rate
```

`summary.json` 同时保存 `final` 与 `best`，至少包括：

```text
relative_l2, mae, k_estimate, h_estimate,
k_relative_error_percent, h_relative_error_percent,
best_epoch, training_seconds, peak_rss_mb, seed
```

参数真值误差只用于训练结束后的评价，不参与 checkpoint 选择。

### 4.3 配置文件

新增配置，禁止覆盖现有配置：

```text
configs/pinn_forward_robin_smoke.yaml
configs/pinn_forward_robin.yaml
configs/pinn_inverse_h_smoke.yaml
configs/pinn_inverse_h.yaml
configs/pinn_inverse_kh_smoke.yaml
configs/pinn_inverse_kh.yaml
configs/pinn_inverse_kh_init_*.yaml
```

基线建议先保持与现有项目相同的空间、时间范围、热源和网络，再通过独立开发种子的预算实验选择正式 epoch 与采样密度。正式统计扩展为五种子，只改变研究问题和预注册预算协议允许的字段。Robin 合成算例的初始候选值如下，必须在 smoke、预算选择与可辨识性检查后、正式运行前冻结：

```yaml
problem:
  k: 0.1
  boundary:
    left:   {type: robin, h: 0.2, ambient: 0.0}
    right:  {type: robin, h: 0.2, ambient: 0.0}
    bottom: {type: robin, h: 0.2, ambient: 0.0}
    top:    {type: robin, h: 0.2, ambient: 0.0}
inverse:
  targets: [k, h]
  initial_k: 0.05
  initial_h: 0.10
  minimum_k: 1.0e-6
  minimum_h: 1.0e-6
```

这里的 `h=0.2` 是无量纲合成实验候选值，不代表真实材料或设备参数；正式结果报告必须明确这一边界。

### 4.4 汇总和绘图

新增：

- `scripts/run_inverse_parameter_seeds.py`
- `scripts/run_kh_ablation.py`
- `scripts/summarize_kh_runs.py`
- `scripts/audit_kh_protocol.py`
- `scripts/plot_inverse_parameters.py`

输出至少包含：

- `k`、`h` 随 epoch 的轨迹；
- 三个时间切片的参考场、预测场与绝对误差；
- 五种子的参数误差均值、样本标准差与成功次数；
- 初值敏感性图；
- 传感器数量与噪声趋势图；
- manifest 合规运行清单。

汇总器只读取 manifest 指向且同时存在 `summary.json`、`sensor_data.npz`、checkpoint 和配置副本的运行，不扫描 smoke 或失败历史目录。

## 5. 测试与验收

正式训练前必须新增以下测试：

1. Robin FDM 边界离散满足通量等式。
2. `h=0` 退化为 adiabatic。
3. 大 `h` 时边界温度接近 `T_inf`。
4. left/right/bottom/top 外法向符号正确。
5. 常温 `T=T_inf`、零热源时保持稳态。
6. `k`、`h` 始终为正数。
7. `h-only` 时 `k` 不发生变化。
8. `k+h` 时两个参数都出现在 checkpoint、CSV 和 summary 中。
9. checkpoint 选择代码不读取真实参数误差。
10. 新配置只改变协议允许字段，无绝对路径。
11. 现有 25 项测试继续通过，旧 `k-only` smoke 指标结构保持兼容。

进入正式实验前的最低门槛：

```text
全部测试通过
Robin FDM 网格收敛方向合理
h-only smoke 可更新 h
k+h smoke 可同时更新两个参数
日志、checkpoint、summary、传感器数据均完整
```

## 6. 训练预算选择

现有 `k-only` 实验的 10,000 epoch 约需 5 分钟，但联合反演更难，正式预算不直接沿用旧值，也不凭感觉无限加长。使用不进入正式统计的开发种子 `314159`，执行以下 6 个候选：

```text
epoch ∈ {10000, 20000, 30000}
sampling ∈ {
  base:  Nf=5000,  Nic=1000, Nbc=500,
  dense: Nf=10000, Nic=2000, Nbc=1000
}
```

选择规则在运行前固定：

1. checkpoint 仍只按验证温度 MSE 选择。
2. 先排除出现数值异常、边界残差异常或日志不完整的候选。
3. 在剩余候选中，选择验证温度 MSE 距最优值不超过 5% 的最小计算预算。
4. `k/h` 真值误差只在预算冻结后用于报告，不参与预算选择。
5. 一旦正式五种子开始，不再根据正式结果修改 epoch、采样数量或验收线。

这样可以把白天无人使用机器的算力用于确认“更长训练是否真的有效”，同时避免用真实参数挑选训练预算造成信息泄漏。

## 7. 分阶段实验矩阵

### 阶段 A：数值基线

1. Robin FDM 运行 `21×21`、`31×31`、`41×41` 网格收敛。
2. 固定真实 `k、h`，运行 PINN 正问题五种子：`7、42、123、2026、31415`。
3. 检查场误差、热点误差和边界残差。

只有 FDM/PINN 的 Robin 边界均通过，才进入反演。

### 阶段 B：单参数 h 反演

- 已知 `k=0.1`；
- 只训练 `h` 和网络权重；
- 16 个空间传感器、0 噪声；
- 五种子 `7、42、123、2026、31415`；
- checkpoint 只按验证温度 MSE 选择。

目的：先证明边界参数本身可以从当前观测协议中恢复。若 `h-only` 无法稳定恢复，禁止直接进入 `k+h` 联合反演。

### 阶段 C：k+h 联合反演基线

- 同时训练 `k`、`h` 和网络权重；
- 保持阶段 B 的传感器与种子；
- 单独报告场误差、`k` 误差和 `h` 误差。

预注册候选验收线：

```text
Relative L2 <= 5%
k relative error <= 5%
h relative error <= 10%
五种子中至少 4 次同时满足以上条件
技术执行失败数 = 0
```

这是实验开始前的工程验收规则，不是已取得结果。若 smoke 后发现量纲或观测协议明显不合理，只能在正式运行前修改并记录原因；正式运行后不得为了美化结果回改门槛。

### 阶段 D：初值敏感性

在联合反演基线成功后，使用五种子检查以下初值：

```text
baseline: k0=0.05, h0=0.10
k-low:    k0=0.02, h0=0.10
k-high:   k0=0.15, h0=0.10
h-low:    k0=0.05, h0=0.04
h-high:   k0=0.05, h0=0.30
```

共 25 次运行，其中 baseline 五次可复用阶段 C，因此新增 20 次。初值实验必须逐项只改变一个初始参数，避免把多个变化混成一个结论。

### 阶段 E：精选稳健性实验

仅在阶段 C 达标后执行：

采用单因素协议，不直接执行全因子矩阵：

```text
传感器轴：sensor_count ∈ {8, 16, 32}, noise=0
噪声轴：  noise_level ∈ {0.00, 0.01, 0.03}, sensor_count=16
正式种子：{7, 42, 123, 2026, 31415}
```

两个轴合计 25 个唯一运行，阶段 C 的 `16 sensors + 0 noise` 五次可复用，因此最多新增 20 次。相较最低矩阵，五种子能提供更稳定的均值、样本标准差和成功率估计。

停止规则：先完成 1% 噪声五种子并审计。如果 1% 下五次全部恢复失败，则暂缓 3% 档，先分析 `k/h` 相关性、传感器位置和时间覆盖；只有形成明确新假设或确认仍需刻画失败程度后才执行 3%。5% 噪声不在本轮预注册范围。

## 8. 按需白天分段执行

取消夜间训练，也不预占连续多个工作日。后续只有在用户明确通知“开始做”并给出当次可用时间后，才执行当前最高优先级任务段；能完成多少就完成多少，时间到即保存断点。后续任务段是否继续，由用户另行决定。

任务段彼此独立、按优先级排列：

| 段 | 内容 | 最小交付 | 是否可在此停止 |
|---|---|---|---|
| P0 | Robin/FDM/PINN 边界实现与测试 | 代码、测试、smoke 配置；旧 `k-only` 回归通过 | 可以 |
| P1 | Robin smoke 与训练预算 benchmark | 6 个开发候选、耗时/内存/验证曲线、冻结预算 | 可以 |
| P2 | `h-only` 与 `k+h` 正式基线 | 每类五种子、协议审计、严格汇总 | 可以，且已形成最核心拓展结果 |
| P3 | 初值敏感性 | **已完成**：四个新增组×五种子，共 20 runs，四组均 5/5 | 已形成正式证据 |
| P4 | 传感器数量 | **已完成**：8、32 传感器零噪声五种子，共 10 runs | 8 sensors 4/5；32 sensors 5/5 |
| P5 | 噪声稳健性 | **已完成 1%**：五种子，技术 5/5、指标 4/5；3% 未执行 | 先分析 h 高方差再决定 3% |
| P6 | 证据与报告固化 | **已完成**：README、EVIDENCE、日志、失败案例、图表和报告一致 | 完成性审计 148/148 |
| P7 | FastAPI/Three.js 展示 | 可运行接口与可视化 Demo | 独立于长训练，可另行决定 |

执行原则：

1. 每次只推进一个最高优先级未完成段，不同时铺开多个方向。
2. P0、P1、P2 为核心路线；如果可用时间有限，优先做到 P2，P3～P5 都是可选增强。
3. 单次时间不足以完成五种子时，允许保存为“组内未完成”；下一次从 manifest 续跑，但在五种子齐全前不发布组均值或成功率。
4. 如果前置闸门失败，剩余时间优先用于诊断和修复，不跳过失败去跑后续矩阵。
5. 不承诺总工作日数；每次结束后只报告本次完成项、剩余队列和下一最高优先级段。
6. 若单 run 超过 30 分钟，应在当次窗口内拆分队列，或完成 CPU/GPU 一致性审计后迁移；同一个正式汇总不得混用未经审计的设备协议。

白天批处理执行器必须具备：

- `--dry-run`；
- `--max-runs`；
- 完整结果存在时跳过；
- 单次异常隔离并记录失败原因；
- 每个 run 后刷新 manifest；
- 可断点续跑；
- 当次总运行时长或硬截止时间保护；
- 截止前预留一个单次 run 的安全时间，不够时不启动新 run；
- 退出前写入当前 manifest、最后完成 run、剩余队列和退出原因；
- 下次获准执行时只从未完成或不合规的 run 继续；
- 正常批次结束后确认训练进程已退出，不自动关机；
- 不覆盖现有结果目录。

本轮二维小网络可以继续使用现有 CPU 环境，以保持与既有证据可比。RTX 4070 Ti 的独立 CUDA 环境留给后续多工况参数化 PINN；切换设备前需做同种子、同配置的 CPU/GPU 协议审计。

## 9. 结果决策树

```text
Robin 数值测试失败
  → 修边界离散/法向符号，不训练

h-only 五种子不稳定
  → 调整传感器时间与空间覆盖，检查 h 可辨识性
  → 不运行联合反演

h-only 稳定、k+h 不稳定
  → 分析 k/h 梯度、参数相关性和初值轨迹
  → 尝试分阶段释放参数或增加可辨识观测
  → 不直接扩大消融矩阵

k+h 基线达标
  → 初值敏感性
  → 精选传感器/噪声实验
  → 固化证据和报告
```

若需要分阶段释放参数，应新建协议配置并与同时训练基线公平对照，例如先固定 `k` 训练 `h`，再同时释放 `k+h`；不得只保留效果最好的一条训练策略。

## 10. 工程展示阶段

科学实验形成稳定结论后，再实施：

### FastAPI

建议接口：

```text
GET  /health
POST /predict-field
POST /inverse-parameters
GET  /runs/{run_id}/summary
```

推理服务只加载固定 checkpoint；长时间训练不通过同步 HTTP 请求执行。接口返回网格坐标、时间、温度场、参数估计和模型元数据。

### Three.js

展示内容：

- 二维芯片表面的 3D 高度或颜色温度场；
- 时间轴播放；
- 传感器位置；
- FDM/PINN/绝对误差切换；
- `k`、`h` 估计轨迹与最终值；
- 合成数据和适用边界说明。

工程展示不改变科学实验结论，只消费已经冻结的结果和 checkpoint。

## 11. 可选第三阶段：多工况参数化 PINN

前两阶段全部完成后，才评估把网络输入扩展为：

```text
(x, y, t, k, h, source_amplitude) → T
```

该阶段目标是用一个模型覆盖多个工况，而不是为每组参数重新训练一个模型。需单独设计训练工况、插值测试工况和外推测试工况，并与逐工况 FDM/PINN 比较精度和推理时间。如后续获准实施，应再拆成数据生成、CUDA 协议审计、训练和测试等独立任务段，不预占固定工作日；在完成前只能标记为计划中。

## 12. 证据与交付物

完成每个阶段后同步维护：

- `README.md`：运行命令、当前完成状态和限制；
- `configs/`：冻结的 smoke/正式配置；
- `tests/`：边界、参数、协议和兼容性测试；
- `results/`：全部运行、manifest、原始 CSV、图表；
- `FAILURE_CASES.md`：不可辨识、错误选模、异常收敛等失败；
- `EXPERIMENT_LOG.md`：执行顺序、耗时和中断恢复点；
- `EVIDENCE.md`：每个可对外数字对应的文件和命令；
- 新版实验报告：仅在正式矩阵完成并审计后生成。

最终完成定义：

```text
代码与测试通过
五种子正式结果完整
协议审计通过
失败运行未被隐藏
README/EVIDENCE/实验日志一致
报告逐项可追溯到原始结果
```

在达到该定义前，简历只能写“正在扩展 Robin 边界与多参数反演”，不得写成已完成结果。
