# -*- coding: utf-8 -*-
"""Flask 训练页：两个训练工作者的混合精度（FP16 + 梯度缩放）演示。"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .trainer import (
    BATCH_MAX_STEPS,
    BATCH_MIN_STEPS,
    BatchConflict,
    BatchNotFound,
    Trainer,
    TrainerBusy,
)


def create_app() -> Flask:
    app = Flask(__name__)
    # 每步之间留一点间隔，便于在页面上看到运行中进度；可用环境变量调整/置 0
    try:
        delay = float(os.environ.get("BATCH_STEP_DELAY", "0.03"))
    except ValueError:
        delay = 0.03
    trainer = Trainer(batch_step_delay=delay)

    def _json_error(msg: str, code: int = 400):
        return jsonify({"ok": False, "error": msg}), code

    def _batch_error(exc: Exception):
        if isinstance(exc, TrainerBusy):
            return _json_error(str(exc), 409)
        if isinstance(exc, BatchConflict):
            return _json_error(str(exc), 409)
        if isinstance(exc, BatchNotFound):
            return _json_error(f"找不到提交号 {exc.args[0]!r} 的批次", 404)
        return _json_error(str(exc), 400)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/state")
    def get_state():
        return jsonify({"ok": True, **trainer.snapshot()})

    @app.get("/api/dataset")
    def get_dataset():
        return jsonify({"ok": True, **trainer.dataset_preview()})

    @app.get("/api/diagnostic")
    def get_diagnostic():
        return jsonify({"ok": True, **trainer.diagnostic()})

    @app.post("/api/train/step")
    def train_step():
        """单步训练。

        JSON 可选字段：
          hold_worker: null/0/1 —— 暂扣哪一路的梯度（null=不暂扣，同步收敛）
        """
        body = request.get_json(silent=True) or {}
        hold = body.get("hold_worker")
        if hold is not None and hold not in (0, 1):
            return _json_error("hold_worker 只允许 0、1 或 null")
        try:
            result = trainer.begin_step(hold)
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/train/release")
    def release_held():
        """放行当前被暂扣的梯度，继续收敛/重试流程。"""
        try:
            result = trainer.release()
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/train/late")
    def late_return():
        """演示迟到回传：把已过期尝试的暂扣梯度送回，应被拒绝。"""
        body = request.get_json(silent=True) or {}
        attempt = body.get("attempt_no", 1)
        try:
            result = trainer.release_late(attempt)
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/train/cancel")
    def cancel_step():
        try:
            result = trainer.cancel_step()
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    # ------------------------------------------------------------------ #
    # 连跑批次
    # ------------------------------------------------------------------ #
    @app.post("/api/train/batch")
    def start_batch():
        """提交连跑批次：body {"commit_id": "…", "steps": 2..100}。

        同提交号同步骤重复提交 → 返回原批次进度/终态（created=false）；
        同提交号改步数 → 409；暂扣梯度未放行或已有批次在跑 → 409。
        """
        body = request.get_json(silent=True) or {}
        commit_id = body.get("commit_id")
        steps = body.get("steps")
        if commit_id is None or steps is None:
            return _json_error("需要 commit_id 和 steps")
        if isinstance(steps, float) and steps.is_integer():
            steps = int(steps)
        if isinstance(steps, bool) or not isinstance(steps, int):
            return _json_error("steps 必须是整数")
        if not (BATCH_MIN_STEPS <= steps <= BATCH_MAX_STEPS):
            return _json_error(
                f"steps 必须在 {BATCH_MIN_STEPS}～{BATCH_MAX_STEPS} 之间")
        try:
            result = trainer.start_batch(commit_id, steps)
        except (TrainerBusy, BatchConflict, ValueError) as exc:
            return _batch_error(exc)
        return jsonify({"ok": True, **result,
                        "running": trainer.batch_status()["running"]})

    @app.get("/api/train/batch/<commit_id>")
    def get_batch(commit_id: str):
        """按提交号查询批次进度或终态。"""
        try:
            batch = trainer.get_batch(commit_id)
        except (BatchNotFound, ValueError) as exc:
            return _batch_error(exc)
        return jsonify({"ok": True, "batch": batch,
                        "state": trainer.snapshot()["state"],
                        "running": trainer.batch_status()["running"]})

    @app.post("/api/config/scale")
    def set_scale():
        body = request.get_json(silent=True) or {}
        try:
            value = float(body.get("scale"))
            result = trainer.set_scale(value)
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except (TypeError, ValueError) as exc:
            return _json_error(f"缩放倍数无效：{exc}")
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/config/lr")
    def set_lr():
        body = request.get_json(silent=True) or {}
        try:
            value = float(body.get("lr"))
            result = trainer.set_lr(value)
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except (TypeError, ValueError) as exc:
            return _json_error(f"学习率无效：{exc}")
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/reset")
    def reset():
        try:
            snapshot = trainer.reset()
        except TrainerBusy as exc:
            return _json_error(str(exc), 409)
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, **snapshot})

    return app


app = create_app()


if __name__ == "__main__":
    # 本机直接运行：python -m app.web
    app.run(host="0.0.0.0", port=8000, debug=False)
