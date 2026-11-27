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
| Docker Compose 启动 | `Dockerfile` + `docker-compose.yml`，映射 8000 端口 |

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
| POST | `/api/train/release` | 放行暂扣梯度，继续收敛/重试 |
| POST | `/api/train/late` | 模拟迟到回传，body `{"attempt_no":1}`，过期即拒收 |
| POST | `/api/train/cancel` | 取消暂扣中的训练步 |
| POST | `/api/config/scale` | 设置缩放倍数 `{"scale":1024}` |
| POST | `/api/config/lr` | 设置学习率 `{"lr":0.5}` |
| POST | `/api/reset` | 重置权重/步数/倍数 |

## 五、实测记录（本仓库交付前在本机运行）

环境：Python 3.11.2 + Flask 3.1.3 + NumPy 2.4.6（CPU）。

1. **单元/接口测试**：`python -m unittest discover -s tests` → **20 项全部通过**，
   覆盖等量分片、FP16 溢出阈值、正常更新、溢出减半重试成功、重试仍溢出失败且权重步数不变、
   暂扣阻塞、迟到拒收、取消、手动 SGD 数值对账、15 步损失下降、重置等。
2. **真实 HTTP 试跑**（flask 开发服务器，curl 逐接口调用）：
   - 建议倍数 139024.4 下开步暂扣工作者 0，首轮 `finite=False`；
   - 放行后倍数自动减半为 69512.2 并重算同一批（尝试 2）；
   - 首轮梯度迟到回传 → `late_rejected`（stale=1, current=2）；
   - 放行尝试 2 → 更新成功，步数 0 → 1，权重由 `[0,0], b=0` 变为
     `w=[0.3369, 0.2167]`；
   - 连续 5 个同步步后损失由 0.6931 降至 **0.18541**；
   - 倍数设为 6.5e10：两轮均溢出，本步失败，步数与权重保持不变
     （倍数经两次减半保留为 1.625e10）。

复现命令：

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## 六、未完成 / 已知限制

- 本机环境未安装 Docker（`docker` 命令不存在），`Dockerfile` 与 `docker-compose.yml`
  已按标准 python:3.11-slim 镜像编写并通过配置核对，但**未在本机实际构建运行**，
  需在有 Docker 的环境执行 `docker compose up --build` 验证。
- “两个工作者”为同一进程内的逻辑模拟（两个等量分片 + 独立梯度计算 + 独立 FP16 结果），
  非跨进程/跨网络分布式；线程锁保证编排状态一致。
- 训练状态保存在进程内存中，重启即恢复初始值；未做持久化。
- 使用 Flask 内置开发服务器，适合演示；若上生产建议换 gunicorn/uwsgi。
- 数据集为固定种子的线性可分合成数据（48 个样本），未接入真实产线数据与文件上传。
