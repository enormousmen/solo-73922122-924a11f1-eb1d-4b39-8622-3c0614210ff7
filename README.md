# 产线缺陷分类器 · 双工作者混合精度训练台

Flask + NumPy 实现的 CPU 二分类器（逻辑回归），模拟两个训练工作者分担同一批样本、
以 FP16 梯度缩放做混合精度训练的完整流程，含溢出减半重试与迟到梯度拒收演示。

## 一、需求与实现对照

| 需求 | 实现位置 |
| --- | --- |
| 两个训练工作者分担同一批样本、两路等量 | `app/trainer.py` 构造时把 48 个样本切成 24 + 24 两个分片 |
| Flask + NumPy 训练页，内置 CPU 二分类器 | `app/web.py`、`app/classifier.py`（逻辑回归 + BCE，仅依赖 NumPy） |
| 网页可设缩放倍数、单步训练 | 页面「参数设置」「训练控制」；`POST /api/config/scale`、`POST /api/train/step` |
| 可暂扣一路首次算出的梯度 | `hold_worker=0/1`，状态机进入 `held`，等待 `/api/train/release` 放行 |
| 各路平均梯度 × 本轮倍数后转 FP16 | `classifier.scale_to_fp16()`（`np.float16`，超 65504 即 inf） |
| 两份同轮结果都有限，才 FP32 还原、求平均、一次 SGD | `Trainer._apply_update()`：逐路 unscale → 两路平均 → `w ← w − lr·g` |
| 任一路溢出 → 倍数减半，原权重重算同一批，不等暂扣路 | `Trainer._resolve_attempt()` + 重试轮 `_compute_attempt()`；重算只基于当前冻结的原权重 |
| 迟到的首轮梯度不能参与更新 | `/api/train/late`：尝试号与当前轮不一致即判过期，返回 `late_rejected`，不触碰权重 |
| 重试仍溢出 → 报失败，权重和步数照旧 | 第二轮仍溢出时 `_fail_step()`：仅记录失败与减半后的倍数，`w/b/step` 完全不变 |
| 网页查看缩放倍数、步数、权重 | 页面「运行状态」卡片实时展示（另有损失、尝试号、各轮 FP16 明细、事件日志） |
| 训练页可填 2～100 步、带提交号一次发出 | 「连跑批次」面板：提交号 + 步数；`POST /api/train/batch` 校验 2～100 的整数 |
| 服务端按现有同步单步规则逐步更新，缩放倍数沿用上一步 | `Trainer._advance_batch_locked()` 每步调用现有 `_begin_round_locked()` + `_run_synchronous()`；倍数不回滚、不清零 |
| 批内省去每步的全量状态构建 | 批内只走 `_compute_attempt/_resolve_attempt`，不调用 `bce_loss`、不序列化 `attempts`、不生成快照；每步仅记录一条进度 |
| 有一步失败就停，保留已提交权重/步数/失败步留下的倍数 | `_advance_batch_locked()` 遇 `failed` 即置 `status=failed`、`stop_code=step_failed` 并停止后台线程；失败步两次减半后的倍数原样保留 |
| 运行中可按提交号查进度 | `GET /api/train/batch/<提交号>`；视图在**同一把锁**内取完成数、累计步数、权重、倍数 |
| 有暂扣梯度时拒绝开批 | `start_batch()` 在 `state=held` 时抛 `TrainerBusy`（HTTP 409） |
| 连跑结束前其他训练/调参/重置报忙 | 所有单步/放行/迟到/取消/改倍数/改学习率/重置入口统一走 `_ensure_batch_idle_locked()` → 409 |
| 浏览器断线后训练继续 | 批次由服务端后台线程推进，与 HTTP 连接无关；页面只是轮询 |
| 同提交号同步骤只返回原批进度/终态 | 进程内 `_batches[commit_id]` 永久保留；`start_batch` 命中即返回（`created=false`），不重复训练 |
| 同提交号改步数报冲突 | `BatchConflict` → HTTP 409，提示原步数与本次步数 |
| Docker Compose 启动、页面查看连跑结果和停止原因 | `docker-compose.yml`；页面「连跑结果与停止原因」卡片 + 逐步表格 |

### 连跑批次规则细节

- 提交后**立即在请求线程内推进第一步**，因此提交响应里就能看到 `completed_steps ≥ 1`
  （或已经结束的终态），随后剩余步骤由后台线程接力。
- 批次状态：`running` → `completed`（全部成功）/ `failed`（某步两轮尝试均溢出）。
  终态字段 `stop_code`（`completed` / `step_failed` / `internal_error`）与
  `stop_reason`（中文说明）写入批次记录，页面直接展示。
- 同一时刻只允许一个批次；批次结束后记录仍保留，重复提交按提交号回答。
- 进度视图的一致性：`step == start_step + completed_steps`，
  且 `steps[-1].step_after == step`、`steps[-1].weights_after == weights`、
  `steps[-1].scale_after == scale`（测试逐次轮询校验）。
- 失败步也记入 `steps`（`status=failed`），但不计入 `completed_steps`，也不推进累计步数。
- 连跑期间 `/api/state` 的 `state` 显示为 `running`（内部状态机仍按原规则使用
  `idle/held`，不放松任何校验）。

### 训练时序（暂扣模式）

1. `POST /api/train/step {"hold_worker":0}` —— 两路各自用当前权重算分片平均梯度（FP32），
   乘倍数转 FP16；工作者 0 的结果暂扣，页面显示各值与是否有限。
2. `POST /api/train/release` —— 放行首轮：
   - 两路均有限 → FP32 还原 → 平均 → SGD，步数 +1；
   - 任一溢出 → 倍数减半，两路用**原权重**重算同一批（尝试 2），不等待暂扣路，
     工作者 0 的重试梯度继续暂扣。
3. `POST /api/train/late {"attempt_no":1}` —— 首轮梯度此时“迟到”，因尝试号过期被拒收。
4. 再次 `release` —— 放行尝试 2：有限则更新成功；仍溢出则本步失败、权重步数不变。
5. 不暂扣时（`hold_worker=null`）两轮尝试在一次请求内同步收敛。

## 二、启动方式

### Docker Compose（推荐）

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000
```

### 本机直接运行

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_local.sh        # 等价于 flask --app app.web run --host 0.0.0.0 --port 8000
```

若系统缺少 `venv` 模块（如本机 Debian），可直接：
`pip install --user -r requirements.txt && ./run_local.sh`。
连跑每步间隔由环境变量 `BATCH_STEP_DELAY` 控制（默认 `0.03` 秒，设 `0` 全速）。

## 三、页面操作说明

- **运行状态**：状态机（idle/held）、轮次/尝试号、已完成步数、缩放倍数、学习率、
  当前 BCE 损失、权重 w 与偏置 b。
- **参数设置**：缩放倍数（正数）与学习率；「取演示溢出建议值」会根据当前权重下
  两路梯度幅度，给出一个“首轮必溢出、减半后必有限”的倍数，便于稳定演示。
- **训练控制**：
  - 单步训练（不暂扣）/ 单步并暂扣一路；
  - 放行暂扣梯度、模拟首轮迟到回传（进入尝试 2 后可用）、取消本步；
  - 「一键演示」自动完成：设置建议倍数 → 暂扣开步 → 放行触发溢出减半 →
    迟到首轮被拒 → 放行重试梯度 → SGD 更新；
  - 重置全部状态。
- **连跑批次（2～100 步 · 一次提交）**：
  - 填写提交号（「新提交号」可生成）与步数，点「开始连跑」一次发出；
  - 「按提交号查询进度」可随时拉取进度或终态；
  - 同一提交号 + 同一步数重复提交只返回原批次（不会重复训练），改步数返回冲突；
  - 连跑进行中，页面上单步/调参/重置按钮自动禁用（服务端同样返回 409）；
  - 暂扣梯度未放行时开批会返回忙。
- **连跑结果与停止原因**：提交号、状态、本批完成数/提交步数、累计步数、当前倍数、
  权重，以及停止原因（全部完成 / 某步失败 / 内部错误）和逐步明细表。
  页面刷新或重开后会按 `last_batch_id` 回看最近的批次结果；若批次仍在跑则自动续上轮询。
- **各轮尝试明细**：每路每轮的 FP32 平均梯度、乘倍数后的 FP16 值、是否有限。
- **数据集预览**：合成产线样本（温度偏差、振动幅度 → 合格/缺陷）及分片数量。

## 四、API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 训练页 |
| GET | `/api/state` | 完整状态快照（权重、步数、倍数、尝试明细、日志） |
| GET | `/api/dataset` | 数据集预览 |
| GET | `/api/diagnostic` | 两路原始梯度幅度与演示用建议倍数 |
| POST | `/api/train/step` | 单步训练，body `{"hold_worker": null\|0\|1}` |
| POST | `/api/train/batch` | 提交连跑批次，body `{"commit_id": "…", "steps": 2..100}`；`created` 表示是否新建 |
| GET | `/api/train/batch/<commit_id>` | 按提交号查批次进度/终态；未知提交号 404 |
| POST | `/api/train/release` | 放行暂扣梯度，继续收敛/重试 |
| POST | `/api/train/late` | 模拟迟到回传，body `{"attempt_no":1}`，过期即拒收 |
| POST | `/api/train/cancel` | 取消暂扣中的训练步 |
| POST | `/api/config/scale` | 设置缩放倍数 `{"scale":1024}` |
| POST | `/api/config/lr` | 设置学习率 `{"lr":0.5}` |
| POST | `/api/reset` | 重置权重/步数/倍数 |

连跑相关错误码：暂扣未放行 / 已有批次在跑 / 同提交号改步数 → **409**；
提交号不存在 → **404**；步数越界或类型不对 → **400**。

## 五、实测记录（本仓库交付前在本机运行）

环境：Python 3.11.2 + Flask 3.1.3 + NumPy 2.4.6（CPU）。本机以
`python3 get-pip.py --user` 安装依赖（系统 Python 无 pip / 无 venv 模块），
测试与试跑均用系统 `python3` 直接执行。

1. **单元/接口测试**：`python3 -m unittest discover -s tests` → **39 项全部通过**
   （原有 20 项 + 连跑新增 19 项），新增覆盖：
   - 连跑 5 步全部成功、步数与权重同 5 次手工同步步逐位一致；
   - 单步溢出减半后，下一步沿用减半后的倍数继续，批次仍完成；
   - 首步即失败：`status=failed`、`step` 不变、权重不变、倍数保留两次减半值；
   - 批内第 2 步失败（mock 强制溢出）：第 1 步权重/步数保留，第 3 步不再执行；
   - 同提交号同步骤重送（运行中/结束后）返回原批次且不重复训练；改步数抛冲突；
   - 暂扣未放行时拒批；批次运行中单步/放行/迟到/取消/改倍数/改学习率/重置全部报忙；
   - 逐次轮询校验进度一致性（完成数、累计步数、权重、倍数同源）；
   - HTTP 层：接口返回码、409 冲突/忙、404 未知提交号、浏览器断线后批次仍到终态。
2. **真实 HTTP 试跑**（Flask 开发服务器 + 独立客户端脚本，多线程模式）：
   - 连跑 5 步：提交返回 `running 1/5`，`/api/state` 显示 `running`；
     运行中单步/改倍数/改学习率/重置均返回 **409**；同提交号重送返回原进度；
     轮询到 `completed 5/5`，累计步数 5，倍数 1024 不变；
   - 终态重送：`created=false, status=completed, step=5`；改步数 → **409** 冲突；
   - 倍数 1e9 下连跑 3 步：首步失败，`stop_code=step_failed`，
     `stop_reason`“第 1 步（轮次 1）两轮尝试均溢出…失败步留下的缩放倍数 2.5e+08 保留”，
     累计步数 0、权重不变；
   - 建议倍数 1323111.98 下连跑 3 步：第 1 步尝试 2 成功且倍数减半为 661555.99，
     第 2、3 步沿用该倍数（尝试 1）完成，累计步数 16→18；
   - 断线模拟：提交 6 步后客户端不再发任何请求，1.2 秒后查询已 `completed 6/6`；
   - 100 步批次（`BATCH_STEP_DELAY=0.002` 时约 0.29 秒完成）：全程轮询断言
     `step == start_step + completed_steps` 且 `steps[-1]` 的权重/倍数与进度一致；
     结束后 `/api/state` 的 `last_batch_id=hundred`；
   - 暂扣工作者 1 时提交批次 → **409**“梯度仍被暂扣…之后才能开批”；
   - 未知提交号 → **404**。
3. **原有流程回归**：暂扣 → 溢出减半 → 迟到拒收 → 重试更新的完整演示、
   失败步保持权重步数、15 步损失下降等原有用例均继续通过。

复现命令：

```bash
python3 -m unittest discover -s tests -v
# 本机 HTTP 试跑（另开终端）：
python3 -m flask --app app.web run --host 127.0.0.1 --port 8000
```

## 六、未完成 / 已知限制

- 本机环境未安装 Docker（`docker` 命令不存在），`Dockerfile` 与 `docker-compose.yml`
  已按标准 python:3.11-slim 镜像编写并通过配置核对，但**未在本机实际构建运行**，
  需在有 Docker 的环境执行 `docker compose up --build` 验证。
- 连跑批次运行在 Flask 开发服务器的后台线程里：只适用于单进程、单 worker 的部署。
  若换成 gunicorn 多 worker，同一提交号可能落到不同进程，幂等与“只有一个批次在跑”
  的保证会失效（需要共享存储/任务队列）。
- 批次记录只存在进程内存中，进程重启后按提交号查询会返回 404；训练状态本身也仍不持久化。
- 提交号去重只在**同一服务进程内**生效（与需求一致）；未做跨进程/跨重启的提交号表。
- 为便于在页面上观察“运行中”进度，默认每步之间有 30ms 的演示间隔
  （环境变量 `BATCH_STEP_DELAY`，可设为 0）。因此 100 步批次约需 3 秒；
  纯计算本身远快于此。
- “两个工作者”为同一进程内的逻辑模拟（两个等量分片 + 独立梯度计算 + 独立 FP16 结果），
  非跨进程/跨网络分布式；线程锁保证编排状态一致。
- 训练状态保存在进程内存中，重启即恢复初始值；未做持久化。
- 使用 Flask 内置开发服务器，适合演示；若上生产建议换 gunicorn/uwsgi。
- 数据集为固定种子的线性可分合成数据（48 个样本），未接入真实产线数据与文件上传。
