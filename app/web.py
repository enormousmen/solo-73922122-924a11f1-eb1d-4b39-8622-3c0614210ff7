# -*- coding: utf-8 -*-
"""Flask 训练页：两个训练工作者的混合精度（FP16 + 梯度缩放）演示。"""
from __future__ import annotations

from flask import Flask, jsonify, render_template, request

from .trainer import Trainer


def create_app() -> Flask:
    app = Flask(__name__)
    trainer = Trainer()

    def _json_error(msg: str, code: int = 400):
        return jsonify({"ok": False, "error": msg}), code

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
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/train/release")
    def release_held():
        """放行当前被暂扣的梯度，继续收敛/重试流程。"""
        try:
            result = trainer.release()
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
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/train/cancel")
    def cancel_step():
        try:
            result = trainer.cancel_step()
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/config/scale")
    def set_scale():
        body = request.get_json(silent=True) or {}
        try:
            value = float(body.get("scale"))
            result = trainer.set_scale(value)
        except (TypeError, ValueError) as exc:
            return _json_error(f"缩放倍数无效：{exc}")
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/config/lr")
    def set_lr():
        body = request.get_json(silent=True) or {}
        try:
            value = float(body.get("lr"))
            result = trainer.set_lr(value)
        except (TypeError, ValueError) as exc:
            return _json_error(f"学习率无效：{exc}")
        return jsonify({"ok": True, "result": result, **trainer.snapshot()})

    @app.post("/api/reset")
    def reset():
        try:
            snapshot = trainer.reset()
        except ValueError as exc:
            return _json_error(str(exc))
        return jsonify({"ok": True, **snapshot})

    return app


app = create_app()


if __name__ == "__main__":
    # 本机直接运行：python -m app.web
    app.run(host="0.0.0.0", port=8000, debug=False)
