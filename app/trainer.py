# -*- coding: utf-8 -*-
"""训练编排器：模拟两个训练工作者分担同一批样本的混合精度训练。

规则（与需求逐条对应）：
  1. 同一批样本等量切给两路工作者，各自用“当前权重”算本分片平均梯度(FP32)。
  2. 各路把平均梯度乘上本轮缩放倍数后转成 FP16；任一结果非有限即视为溢出。
  3. 两份同轮结果都有限时，才以 FP32 还原尺度、对两路求平均并做一次 SGD 更新。
  4. 任一路溢出：缩放倍数减半，两路用原权重重算同一批（attempt 2），
     无需等待被暂扣的那一路。
  5. 重试（第二轮）仍溢出：宣告本步失败，权重与步数保持不变。
  6. 可暂扣某一路首次算出的梯度；之后“迟到”的首轮梯度因轮次/尝试号过期，
     不能参与任何更新。

连跑批次（需求新增）：
  - 一次提交 N 步（2～100）与提交号，后台线程按上面的同步单步规则逐步推进；
    每步沿用上一步结束时的缩放倍数，批内不再为每步构建完整状态快照。
  - 任一步失败即停止：已完成的权重/步数保留，失败步留下的缩放倍数保留。
  - 批次进行中拒绝开新步、暂扣/放行/取消、调参和重置（TrainerBusy）。
  - 进度可按提交号查询；稳定快照里的“本批完成数/累计步数/权重/倍数”取自同一状态。
  - 同一提交号重复提交步数相同 → 返回原批次进度或终态；步数不同 → BatchConflict。
  - 暂扣梯度未放行时不允许开批。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .classifier import (
    FP16_MAX,
    bce_loss,
    build_dataset,
    scale_to_fp16,
    shard_avg_gradient,
    unscale_fp16,
)

BATCH_MIN_STEPS = 2
BATCH_MAX_STEPS = 100


class TrainerBusy(RuntimeError):
    """连跑批次进行中，其他训练/调参/重置动作被拒绝。"""


class BatchConflict(ValueError):
    """同一提交号被以不同步数重复提交。"""


class BatchNotFound(KeyError):
    """服务进程内不存在该提交号的批次。"""


@dataclass
class BatchRecord:
    """一次连跑批次的进程内记录（保留终态，供同提交号幂等查询）。"""

    commit_id: str
    requested_steps: int
    start_step: int
    start_scale: float
    created_at: float
    status: str = "running"            # running / completed / failed
    completed_steps: int = 0           # 本批成功更新的步数
    stop_code: str | None = None       # completed / step_failed / internal_error
    stop_reason: str | None = None
    steps: list[dict] = field(default_factory=list)
    final_step: int = 0
    final_scale: float = 0.0
    final_weights: dict | None = None
    final_round_id: int = 0
    final_attempt_no: int = 0
    updated_at: float = 0.0
    finished_at: float | None = None


@dataclass
class WorkerResult:
    worker_id: int
    attempt_no: int
    # FP64 原始平均梯度（工作者本地精度）
    grad_w: np.ndarray
    grad_b: float
    # 乘倍数后转出的 FP16 梯度
    scaled_w: np.ndarray
    scaled_b: np.float16
    finite: bool

    def to_dict(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "attempt_no": self.attempt_no,
            "grad_w": [float(v) for v in self.grad_w],
            "grad_b": float(self.grad_b),
            "scaled_w": [float(v) for v in self.scaled_w],
            "scaled_b": float(np.float64(self.scaled_b)),
            "finite": self.finite,
        }


class Trainer:
    def __init__(self, init_scale: float = 1024.0, lr: float = 0.5,
                 n_per_class: int = 24, batch_step_delay: float = 0.0):
        self._lock = threading.RLock()
        self.x, self.y = build_dataset(n_per_class=n_per_class)
        n = self.x.shape[0]
        half = n // 2
        # 等量分片：工作者 0 / 1 各拿一半
        self.shards = {
            0: (self.x[:half], self.y[:half]),
            1: (self.x[half:], self.y[half:]),
        }
        self.shard_sizes = {0: half, 1: n - half}

        self.init_w = np.zeros(2, dtype=np.float64)
        self.init_b = 0.0
        self.init_scale = float(init_scale)
        self.init_lr = float(lr)

        self.w = self.init_w.copy()
        self.b = self.init_b
        self.scale = float(init_scale)
        self.lr = float(lr)
        self.step = 0

        # 状态机：idle（空闲）/ held（有一路梯度被暂扣，等待放行）
        self.state = "idle"
        self.round_id = 0          # 训练步编号（每次 begin_step 递增）
        self.attempt_no = 0        # 当前步内的尝试号：1 首轮，2 减半重试
        self.held_worker: int | None = None
        self.attempts: dict[int, dict[int, WorkerResult]] = {}

        self._log_seq = 0
        self.logs: list[dict] = []
        self.last_action: dict | None = None

        # 连跑批次
        self.batch: BatchRecord | None = None   # 正在运行的批次（一次最多一个）
        # 提交号 → 批次记录；同一服务进程内永久保留，保证重复提交永远返回原批次
        self._batches: dict[str, BatchRecord] = {}
        self.last_batch_id: str | None = None   # 最近一个已结束批次，供页面回看
        # 每步之间的可配置间隔，仅用于演示/测试“运行中查询进度”
        self.batch_step_delay = max(0.0, float(batch_step_delay))

    # ------------------------------------------------------------------ #
    # 日志与快照
    # ------------------------------------------------------------------ #
    def _log(self, level: str, msg: str) -> None:
        self._log_seq += 1
        self.logs.append({"seq": self._log_seq, "level": level, "msg": msg})
        self.logs = self.logs[-100:]

    def snapshot(self) -> dict:
        with self._lock:
            # 连跑期间对外展示 running（内部状态机仍是 idle/held，不放宽任何校验）
            shown_state = ("running"
                           if self.batch is not None and self.state == "idle"
                           else self.state)
            return {
                "state": shown_state,
                "round_id": self.round_id,
                "attempt_no": self.attempt_no,
                "step": self.step,
                "scale": self.scale,
                "lr": self.lr,
                "weights": {"w": [float(v) for v in self.w], "b": float(self.b)},
                "loss": bce_loss(self.x, self.y, self.w, self.b),
                "held_worker": self.held_worker,
                "shard_sizes": dict(self.shard_sizes),
                "dataset_size": int(self.x.shape[0]),
                "attempts": {
                    str(a): {str(wid): r.to_dict() for wid, r in workers.items()}
                    for a, workers in self.attempts.items()
                },
                "last_action": self.last_action,
                "logs": list(self.logs),
                "batch": self._running_batch_summary_locked(),
                "last_batch_id": self.last_batch_id,
            }

    def _running_batch_summary_locked(self) -> dict | None:
        rec = self.batch
        if rec is None:
            return None
        return {
            "commit_id": rec.commit_id,
            "status": rec.status,
            "requested_steps": rec.requested_steps,
            "completed_steps": rec.completed_steps,
        }

    def dataset_preview(self, limit: int = 8) -> dict:
        with self._lock:
            return {
                "features": ["温度偏差", "振动幅度"],
                "rows": [
                    {"x": [float(v) for v in self.x[i]],
                     "y": int(self.y[i])}
                    for i in range(min(limit, self.x.shape[0]))
                ],
            }
    def diagnostic(self) -> dict:
        """返回当前权重下两路原始梯度的幅度信息，并给出演示用缩放倍数建议。

        建议倍数保证：首轮 scale*g_max 超过 FP16 上限（溢出），
        减半后 (scale/2)*g_max 仍在 FP16 有限范围内（重试成功）。
        """
        with self._lock:
            info = {}
            g_max = 0.0
            for wid, (sx, sy) in self.shards.items():
                gw, gb = shard_avg_gradient(sx, sy, self.w, self.b)
                m = float(max(np.abs(gw).max(), abs(gb)))
                g_max = max(g_max, m)
                info[str(wid)] = {
                    "grad_w": [float(v) for v in gw],
                    "grad_b": float(gb),
                    "max_abs": m,
                }
            suggested = 1.5 * FP16_MAX / g_max if g_max > 0 else FP16_MAX
            return {"workers": info, "fp16_max": FP16_MAX,
                    "suggested_scale": float(suggested)}

    # ------------------------------------------------------------------ #
    # 内部：某一轮尝试中两路工作者的计算
    # ------------------------------------------------------------------ #
    def _compute_attempt(self, attempt_no: int) -> dict[int, WorkerResult]:
        results: dict[int, WorkerResult] = {}
        for wid, (sx, sy) in self.shards.items():
            gw, gb = shard_avg_gradient(sx, sy, self.w, self.b)
            scaled_w, scaled_b, finite = scale_to_fp16(gw, gb, self.scale)
            results[wid] = WorkerResult(
                worker_id=wid, attempt_no=attempt_no,
                grad_w=gw, grad_b=gb,
                scaled_w=scaled_w, scaled_b=scaled_b, finite=finite,
            )
        return results

    def _apply_update(self, results: dict[int, WorkerResult]) -> None:
        """两份同轮结果都有限：FP32 还原尺度 → 两路求平均 → 一次 SGD 更新。"""
        avg_w = np.zeros(2, dtype=np.float64)
        avg_b = 0.0
        for r in results.values():
            uw, ub = unscale_fp16(r.scaled_w, r.scaled_b, self.scale)
            avg_w += uw
            avg_b += ub
        avg_w /= len(results)
        avg_b /= len(results)

        old_w, old_b = self.w.copy(), self.b
        self.w = self.w - self.lr * avg_w
        self.b = self.b - self.lr * avg_b
        self.step += 1
        self.last_action = {
            "type": "updated",
            "round_id": self.round_id,
            "attempt_no": self.attempt_no,
            "scale": self.scale,
            "avg_grad_w": [float(v) for v in avg_w],
            "avg_grad_b": float(avg_b),
            "old_weights": {"w": [float(v) for v in old_w], "b": float(old_b)},
            "new_weights": {"w": [float(v) for v in self.w], "b": float(self.b)},
        }
        self._log("info",
                  f"第 {self.round_id} 轮（尝试 {self.attempt_no}）两路结果均有限，"
                  f"FP32 还原并平均后完成 SGD 更新，步数={self.step}")

    def _resolve_attempt(self, results: dict[int, WorkerResult]) -> str:
        """判定一轮尝试的结果：update / overflow。"""
        overflow = [r.worker_id for r in results.values() if not r.finite]
        if not overflow:
            self._apply_update(results)
            return "updated"

        # 任一路溢出 → 倍数减半
        old_scale = self.scale
        self.scale = self.scale / 2.0
        self._log("warn",
                  f"第 {self.round_id} 轮尝试 {self.attempt_no}："
                  f"工作者 {overflow} 的 FP16 梯度溢出，缩放倍数 "
                  f"{old_scale:g} → {self.scale:g}")
        return "overflow"

    # ------------------------------------------------------------------ #
    # 对外动作（单步）
    # ------------------------------------------------------------------ #
    def _ensure_batch_idle_locked(self) -> None:
        if self.batch is not None:
            raise TrainerBusy(
                f"连跑批次 {self.batch.commit_id} 仍在进行"
                f"（{self.batch.completed_steps}/{self.batch.requested_steps}），"
                "完成前不能进行其他训练、调参或重置")

    def begin_step(self, hold_worker: int | None) -> dict:
        """开始一个训练步。

        hold_worker=None：两路同步算完并立即收敛（更新/重试/失败一次完成）。
        hold_worker=0/1：该路首轮（及重试轮）梯度被暂扣，等待 release 放行。
        """
        with self._lock:
            self._ensure_batch_idle_locked()
            if self.state == "held":
                raise ValueError(
                    f"工作者 {self.held_worker} 的梯度仍被暂扣，请先放行或取消本步")
            if hold_worker is not None and hold_worker not in (0, 1):
                raise ValueError("hold_worker 只能是 0 或 1")

            self._begin_round_locked()
            self.held_worker = hold_worker

            if hold_worker is None:
                # 同步模式：最多两轮尝试，全部在本次请求内完成
                return self._run_synchronous()

            # 暂扣模式：先算首轮，扣住指定工作者的结果
            self.state = "held"
            results = self._compute_attempt(1)
            self.attempts[1] = results
            held = results[hold_worker]
            self._log("info",
                      f"第 {self.round_id} 轮开始：工作者 {hold_worker} 的首轮"
                      f"梯度已暂扣（finite={held.finite}），等待放行")
            return {
                "status": "held",
                "round_id": self.round_id,
                "attempt_no": 1,
                "held_worker": hold_worker,
                "held_result": held.to_dict(),
            }

    def _begin_round_locked(self) -> None:
        self.round_id += 1
        self.attempt_no = 1
        self.attempts = {}
        self.held_worker = None
        self.last_action = None

    def _run_synchronous(self) -> dict:
        for attempt in (1, 2):
            self.attempt_no = attempt
            results = self._compute_attempt(attempt)
            self.attempts[attempt] = results
            outcome = self._resolve_attempt(results)
            if outcome == "updated":
                self.state = "idle"
                return {"status": "updated", "round_id": self.round_id,
                        "attempt_no": attempt}
            if attempt == 2:
                return self._fail_step()
        # 理论上不可达
        raise RuntimeError("unreachable")

    def _fail_step(self) -> dict:
        self._log("error",
                  f"第 {self.round_id} 轮重试后仍溢出，本步失败："
                  f"权重与步数保持不变（步数仍为 {self.step}），"
                  f"缩放倍数保留为 {self.scale:g}")
        self.last_action = {
            "type": "failed",
            "round_id": self.round_id,
            "attempt_no": self.attempt_no,
            "scale": self.scale,
            "step_unchanged": self.step,
            "weights_unchanged": {"w": [float(v) for v in self.w],
                                  "b": float(self.b)},
        }
        self.state = "idle"
        self.held_worker = None
        return {"status": "failed", "round_id": self.round_id,
                "attempt_no": self.attempt_no}

    def release(self) -> dict:
        """放行被暂扣的梯度，继续当前训练步的收敛流程。

        若暂扣状态已因重试进入下一轮尝试，旧的首轮结果即为“迟到”，拒绝参与。
        """
        with self._lock:
            self._ensure_batch_idle_locked()
            if self.state != "held":
                raise ValueError("当前没有被暂扣的梯度")
            assert self.held_worker is not None

            # 收敛当前 attempt
            results = self.attempts[self.attempt_no]
            held = results[self.held_worker]
            self._log("info",
                      f"放行工作者 {self.held_worker} 第 {self.attempt_no} 轮"
                      f"（尝试 {self.attempt_no}）梯度（finite={held.finite}）")
            outcome = self._resolve_attempt(results)
            if outcome == "updated":
                self.state = "idle"
                self.held_worker = None
                return {"status": "updated", "round_id": self.round_id,
                        "attempt_no": self.attempt_no, "late_rejected": False}

            # 溢出 → 减半后用原权重重算，无需等待被暂扣的一路
            if self.attempt_no == 2:
                return self._fail_step() | {"late_rejected": False}

            self.attempt_no = 2
            retry_results = self._compute_attempt(2)
            self.attempts[2] = retry_results
            new_held = retry_results[self.held_worker]
            self._log("info",
                      f"两路已用原权重重算同一批（尝试 2，倍数={self.scale:g}）；"
                      f"工作者 {self.held_worker} 的重试梯度继续暂扣。"
                      f"此刻若首轮梯度迟到，将按过期结果拒绝")
            return {
                "status": "held",
                "round_id": self.round_id,
                "attempt_no": 2,
                "held_worker": self.held_worker,
                "held_result": new_held.to_dict(),
                "late_rejected": False,
            }

    def release_late(self, attempt_no: int | None = None) -> dict:
        """显式模拟“迟到回传”：把某个已过期尝试的暂扣梯度送回来。

        只有当前仍处于 held 状态、且送回的尝试号不是当前尝试时才构成迟到；
        迟到梯度一律拒绝，不参与更新。
        """
        with self._lock:
            self._ensure_batch_idle_locked()
            if self.state != "held":
                raise ValueError("当前没有暂扣中的训练步，无法演示迟到回传")
            target = attempt_no if attempt_no is not None else 1
            if target == self.attempt_no:
                raise ValueError(
                    f"尝试 {target} 就是当前轮次，请用普通放行接口；"
                    "迟到回传必须指向已过期的旧尝试")
            if target not in self.attempts:
                raise ValueError(f"不存在尝试 {target} 的暂扣结果")
            stale = self.attempts[target][self.held_worker]
            self._log("warn",
                      f"工作者 {self.held_worker} 的尝试 {target} 梯度迟到"
                      f"（当前已到尝试 {self.attempt_no}）：首轮/旧轮结果过期，"
                      f"拒绝参与更新")
            return {
                "status": "late_rejected",
                "round_id": self.round_id,
                "stale_attempt_no": target,
                "current_attempt_no": self.attempt_no,
                "held_worker": self.held_worker,
                "stale_result": stale.to_dict(),
            }

    def cancel_step(self) -> dict:
        """取消暂扣中的训练步：丢弃全部中间结果，权重/步数/倍数不变。"""
        with self._lock:
            self._ensure_batch_idle_locked()
            if self.state != "held":
                raise ValueError("当前没有暂扣中的训练步")
            rid = self.round_id
            self._log("warn",
                      f"第 {rid} 轮被手动取消，中间梯度丢弃，权重/步数/倍数不变")
            self.state = "idle"
            self.held_worker = None
            self.attempts = {}
            return {"status": "cancelled", "round_id": rid}

    def set_scale(self, scale: float) -> dict:
        with self._lock:
            self._ensure_batch_idle_locked()
            if self.state == "held":
                raise ValueError("训练步进行中（梯度暂扣），不能修改缩放倍数")
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("缩放倍数必须是正数")
            old = self.scale
            self.scale = float(scale)
            self._log("info", f"缩放倍数手动设置：{old:g} → {self.scale:g}")
            return {"scale": self.scale}

    def set_lr(self, lr: float) -> dict:
        with self._lock:
            self._ensure_batch_idle_locked()
            if not np.isfinite(lr) or lr <= 0:
                raise ValueError("学习率必须是正数")
            self.lr = float(lr)
            return {"lr": self.lr}

    def reset(self) -> dict:
        with self._lock:
            self._ensure_batch_idle_locked()
            if self.state == "held":
                raise ValueError("训练步进行中（梯度暂扣），请先放行或取消")
            self.w = self.init_w.copy()
            self.b = self.init_b
            self.scale = self.init_scale
            self.lr = self.init_lr
            self.step = 0
            self.state = "idle"
            self.round_id = 0
            self.attempt_no = 0
            self.held_worker = None
            self.attempts = {}
            self.last_action = None
            self._log("info", "已重置：权重、步数、缩放倍数恢复初始值")
            return self.snapshot()

    # ------------------------------------------------------------------ #
    # 连跑批次
    # ------------------------------------------------------------------ #
    def start_batch(self, commit_id: str, steps: int) -> dict:
        """提交一个连跑批次；重复提交按提交号幂等。

        返回值：{"created": bool, "batch": 批次进度/终态}。
        - 同一提交号、同一步数：返回原批次的当前进度或终态（不重复训练）。
        - 同一提交号、不同步数：抛出 BatchConflict。
        - 暂扣梯度未放行 / 已有批次在跑：拒绝开批。
        """
        if not isinstance(commit_id, str) or not commit_id.strip():
            raise ValueError("commit_id 必须是非空字符串")
        commit_id = commit_id.strip()
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ValueError("steps 必须是整数")
        if steps < BATCH_MIN_STEPS or steps > BATCH_MAX_STEPS:
            raise ValueError(
                f"steps 必须在 {BATCH_MIN_STEPS}～{BATCH_MAX_STEPS} 之间")

        with self._lock:
            existing = self._batches.get(commit_id)
            if existing is not None:
                if existing.requested_steps != steps:
                    raise BatchConflict(
                        f"提交号 {commit_id} 已提交 {existing.requested_steps} 步，"
                        f"本次为 {steps} 步，步数不一致")
                return {"created": False, "batch": self._batch_view_locked(existing)}

            self._ensure_batch_idle_locked()
            if self.state == "held":
                raise TrainerBusy(
                    f"工作者 {self.held_worker} 的梯度仍被暂扣，请先放行或取消，"
                    "之后才能开批")
            if self.step + steps > 10 ** 9:
                raise ValueError("累计步数过大")

            now = time.time()
            rec = BatchRecord(
                commit_id=commit_id,
                requested_steps=steps,
                start_step=self.step,
                start_scale=self.scale,
                created_at=now,
                updated_at=now,
            )
            self._batches[commit_id] = rec
            self.batch = rec
            self._log("info",
                      f"连跑批次 {commit_id} 开始：共 {steps} 步，"
                      f"起始步数={self.step}，起始倍数={self.scale:g}")
            # 立即在请求线程内推进第一步，保证提交返回时已有可查询的进度
            try:
                self._advance_batch_locked(rec)
            except BaseException as exc:
                rec.status = "failed"
                rec.stop_code = "internal_error"
                rec.stop_reason = f"批次内部错误：{exc!r}"
                self._snapshot_batch_state_locked(rec)
                rec.finished_at = rec.updated_at = time.time()
                self.batch = None
                self.last_batch_id = commit_id
                self._log("error",
                          f"连跑批次 {commit_id} 首步内部错误：{exc!r}")
            if rec.status == "running":
                threading.Thread(
                    target=self._run_batch,
                    args=(rec,),
                    name=f"batch-{commit_id}",
                    daemon=True,
                ).start()
            result = {"created": True, "batch": self._batch_view_locked(rec)}
        return result

    def _run_batch(self, rec: BatchRecord) -> None:
        """后台线程：逐步推进批次；浏览器断线也不影响训练。"""
        try:
            while True:
                if self.batch_step_delay:
                    time.sleep(self.batch_step_delay)
                with self._lock:
                    if rec.status != "running":
                        return
                    self._advance_batch_locked(rec)
                    if rec.status != "running":
                        return
        except BaseException as exc:  # 记录异常终止原因，避免批次永远停在 running
            with self._lock:
                if rec.status == "running":
                    rec.status = "failed"
                    rec.stop_code = "internal_error"
                    rec.stop_reason = f"批次内部错误：{exc!r}"
                    self._snapshot_batch_state_locked(rec)
                    rec.finished_at = time.time()
                    rec.updated_at = rec.finished_at
                    self.batch = None
                    self.last_batch_id = rec.commit_id
                    self._log("error",
                              f"连跑批次 {rec.commit_id} 内部错误终止：{exc!r}")

    def _advance_batch_locked(self, rec: BatchRecord) -> None:
        """在锁内推进一整步（沿用现有同步单步规则）。

        批内不做完整状态快照：直接复用 _compute_attempt/_resolve_attempt，
        不调用 bce_loss，也不序列化 attempts。
        """
        if rec.status != "running":
            return
        round_id_before = self.round_id
        self._begin_round_locked()
        scale_before = self.scale
        with np.errstate(over="ignore"):
            outcome = self._run_synchronous()

        step_result = {
            "index": rec.completed_steps + 1,
            "round_id": self.round_id,
            "status": outcome["status"],
            "attempt_no": outcome["attempt_no"],
            "scale_before": float(scale_before),
            "scale_after": float(self.scale),
            "step_after": int(self.step),
            "weights_after": {"w": [float(v) for v in self.w],
                              "b": float(self.b)},
        }
        if outcome["status"] == "updated":
            rec.completed_steps += 1
            rec.steps.append(step_result)
            rec.updated_at = time.time()
            # 日志每步至少一条，但合并成一行，避免百步批次把日志刷满
            if (rec.completed_steps == 1 or rec.completed_steps % 10 == 0
                    or rec.completed_steps == rec.requested_steps
                    or scale_before != self.scale):
                self._log("info",
                          f"连跑批次 {rec.commit_id} 进度 "
                          f"{rec.completed_steps}/{rec.requested_steps}："
                          f"累计步数={self.step}，倍数={self.scale:g}")

        if outcome["status"] == "failed":
            rec.steps.append(step_result)
            rec.status = "failed"
            rec.stop_code = "step_failed"
            rec.stop_reason = (
                f"第 {rec.completed_steps + 1} 步（轮次 {round_id_before + 1}）"
                f"两轮尝试均溢出，按规则停止；已完成的 {rec.completed_steps} 步"
                f"权重与步数保留，失败步留下的缩放倍数 {self.scale:g} 保留")
            self._log("error",
                      f"连跑批次 {rec.commit_id} 在第 "
                      f"{rec.completed_steps + 1} 步失败，停止："
                      f"{rec.stop_reason}")
            self._finish_batch_locked(rec)
            return

        if rec.completed_steps >= rec.requested_steps:
            rec.status = "completed"
            rec.stop_code = "completed"
            rec.stop_reason = (
                f"已完成全部 {rec.requested_steps} 步，"
                f"累计步数={self.step}，倍数={self.scale:g}")
            self._log("info",
                      f"连跑批次 {rec.commit_id} 完成：{rec.requested_steps} 步，"
                      f"累计步数={self.step}")
            self._finish_batch_locked(rec)

    def _finish_batch_locked(self, rec: BatchRecord) -> None:
        rec.finished_at = time.time()
        rec.updated_at = rec.finished_at
        self._snapshot_batch_state_locked(rec)
        self.batch = None
        self.last_batch_id = rec.commit_id

    def _snapshot_batch_state_locked(self, rec: BatchRecord) -> None:
        rec.final_step = int(self.step)
        rec.final_scale = float(self.scale)
        rec.final_weights = {"w": [float(v) for v in self.w],
                             "b": float(self.b)}
        rec.final_round_id = self.round_id
        rec.final_attempt_no = self.attempt_no

    def _batch_view_locked(self, rec: BatchRecord) -> dict:
        """批次进度/终态视图；进度与权重/倍数取自同一持锁时刻。"""
        if rec.status == "running":
            completed = rec.completed_steps
            step_now = int(self.step)
            scale_now = float(self.scale)
            weights_now = {"w": [float(v) for v in self.w],
                           "b": float(self.b)}
            round_now = self.round_id
            attempt_now = self.attempt_no
        else:
            completed = rec.completed_steps
            step_now = rec.final_step
            scale_now = rec.final_scale
            weights_now = rec.final_weights
            round_now = rec.final_round_id
            attempt_now = rec.final_attempt_no
        return {
            "commit_id": rec.commit_id,
            "status": rec.status,
            "requested_steps": rec.requested_steps,
            "completed_steps": completed,
            "remaining_steps": max(0, rec.requested_steps - completed)
            if rec.status == "running" else 0,
            "start_step": rec.start_step,
            "start_scale": rec.start_scale,
            "step": step_now,
            "scale": scale_now,
            "weights": weights_now,
            "round_id": round_now,
            "attempt_no": attempt_now,
            "stop_code": rec.stop_code,
            "stop_reason": rec.stop_reason,
            "created_at": rec.created_at,
            "updated_at": rec.updated_at,
            "finished_at": rec.finished_at,
            "steps": list(rec.steps),
        }

    def get_batch(self, commit_id: str) -> dict:
        """按提交号查询批次进度或终态。"""
        if not isinstance(commit_id, str) or not commit_id.strip():
            raise ValueError("commit_id 必须是非空字符串")
        commit_id = commit_id.strip()
        with self._lock:
            rec = self._batches.get(commit_id)
            if rec is None:
                raise BatchNotFound(commit_id)
            return self._batch_view_locked(rec)

    def batch_status(self) -> dict:
        with self._lock:
            return {
                "running": None if self.batch is None
                else self._running_batch_summary_locked(),
                "records": len(self._batches),
            }
