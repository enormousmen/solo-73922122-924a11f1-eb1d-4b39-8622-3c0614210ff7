# -*- coding: utf-8 -*-
"""CPU 二分类器（逻辑回归）与合成产线缺陷数据。

样本特征：
  x1 温度偏差、x2 振动幅度（已标准化）
标签：
  y=1 缺陷品，y=0 合格品

只用 NumPy，跑在 CPU 上。两个训练工作者各自拿到同一批样本的等量分片，
独立在本地用当前权重计算平均梯度（FP32），再交给训练编排器做
FP16 缩放/溢出判定/还原与 SGD 更新。
"""
from __future__ import annotations

import numpy as np

# FP16 有限值上限（超过它转成 float16 会变成 inf）
FP16_MAX = float(np.finfo(np.float16).max)  # 65504.0


def build_dataset(n_per_class: int = 24, seed: int = 20261126) -> tuple[np.ndarray, np.ndarray]:
    """构造线性可分的二分类数据集，固定随机种子保证可复现。"""
    rng = np.random.default_rng(seed)
    good = rng.normal(loc=(-1.2, -1.0), scale=0.75, size=(n_per_class, 2))
    bad = rng.normal(loc=(1.2, 1.0), scale=0.75, size=(n_per_class, 2))
    x = np.vstack([good, bad]).astype(np.float64)
    y = np.concatenate([np.zeros(n_per_class, dtype=np.float64),
                        np.ones(n_per_class, dtype=np.float64)])
    # 打乱顺序
    order = rng.permutation(x.shape[0])
    return x[order], y[order]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def bce_loss(x: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """整批样本的平均二元交叉熵损失（数值稳定写法）。"""
    z = x @ w + b
    # log(1 + exp(-|z|)) + max(z,0) - z*y
    loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(loss))


def shard_avg_gradient(x: np.ndarray, y: np.ndarray,
                       w: np.ndarray, b: float) -> tuple[np.ndarray, float]:
    """单个工作者在自己的样本分片上计算平均梯度（FP32/FP64 运算）。

    模型 p = sigmoid(x·w + b)，损失对参数的平均梯度：
      grad_w = mean((p - y) * x, axis=0)
      grad_b = mean(p - y)
    """
    p = sigmoid(x @ w + b)
    err = p - y
    grad_w = (x * err[:, None]).mean(axis=0)
    grad_b = float(err.mean())
    return np.asarray(grad_w, dtype=np.float64), grad_b


def scale_to_fp16(grad_w: np.ndarray, grad_b: float,
                  scale: float) -> tuple[np.ndarray, np.float16, bool]:
    """平均梯度乘本轮缩放倍数后转 FP16，并判定是否溢出（含 NaN/inf）。"""
    # 溢出是预期内的受控情况，靠 isfinite 判定，屏蔽 NumPy 的 cast 告警
    with np.errstate(over="ignore"):
        scaled_w = (grad_w * scale).astype(np.float16)
        scaled_b = np.float16(grad_b * scale)
    finite = bool(np.isfinite(scaled_w).all() and np.isfinite(scaled_b))
    return scaled_w, scaled_b, finite


def unscale_fp16(scaled_w: np.ndarray, scaled_b: np.float16,
                 scale: float) -> tuple[np.ndarray, float]:
    """把 FP16 缩放梯度以 FP32 还原尺度。"""
    return scaled_w.astype(np.float64) / scale, float(np.float64(scaled_b) / scale)
