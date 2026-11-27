# -*- coding: utf-8 -*-
"""需求规则核对测试（标准库 unittest，运行：python -m unittest -v）。"""
import unittest

import numpy as np

from app.classifier import FP16_MAX, build_dataset, scale_to_fp16, shard_avg_gradient
from app.trainer import Trainer


class TestDatasetAndShards(unittest.TestCase):
    def test_equal_shards(self):
        t = Trainer()
        self.assertEqual(t.shard_sizes[0], t.shard_sizes[1])
        self.assertEqual(sum(t.shard_sizes.values()), t.x.shape[0])
        # 两分片拼回与原数据集一致
        x0, y0 = t.shards[0]
        x1, y1 = t.shards[1]
        np.testing.assert_array_equal(np.vstack([x0, x1]), t.x)
        np.testing.assert_array_equal(np.concatenate([y0, y1]), t.y)

    def test_dataset_reproducible(self):
        a, ay = build_dataset()
        b, by = build_dataset()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ay, by)


class TestFP16Scaling(unittest.TestCase):
    def test_overflow_threshold(self):
        gw = np.array([1.0, -2.0])
        # 缩放后超过 FP16 上限 -> 非有限
        sw, sb, finite = scale_to_fp16(gw, 0.5, FP16_MAX)
        self.assertFalse(finite)
        self.assertFalse(np.isfinite(sw).all())
        # 小倍数 -> 有限
        sw2, sb2, finite2 = scale_to_fp16(gw, 0.5, 16.0)
        self.assertTrue(finite2)
        self.assertEqual(sw2.dtype, np.float16)


class TestSynchronousStep(unittest.TestCase):
    def test_normal_step_updates_weights_and_step(self):
        t = Trainer(init_scale=1.0, lr=0.5)
        w0, s0 = t.w.copy(), t.step
        r = t.begin_step(hold_worker=None)
        self.assertEqual(r["status"], "updated")
        self.assertEqual(t.step, s0 + 1)
        # 权重被更新（初始权重为零且标签均衡时 grad_b 恰为 0，偏置本步不变属正常）
        self.assertFalse(np.allclose(t.w, w0))
        # 缩放倍数不变
        self.assertEqual(t.scale, 1.0)

    def test_overflow_halves_and_retries_successfully(self):
        t = Trainer(init_scale=1.0)
        diag = t.diagnostic()
        g_max = max(v["max_abs"] for v in diag["workers"].values())
        # 首轮必溢出、减半后必有限
        scale = 1.5 * FP16_MAX / g_max
        t.set_scale(scale)
        w0, b0, s0 = t.w.copy(), t.b, t.step
        with np.errstate(over="ignore"):
            r = t.begin_step(hold_worker=None)
        self.assertEqual(r["status"], "updated")
        self.assertEqual(r["attempt_no"], 2)
        self.assertAlmostEqual(t.scale, scale / 2)
        self.assertEqual(t.step, s0 + 1)
        self.assertFalse(np.allclose(t.w, w0))
        # 首轮确实存在溢出的工作者
        self.assertTrue(any(not res.finite for res in t.attempts[1].values()))
        # 重试轮全部有限
        self.assertTrue(all(res.finite for res in t.attempts[2].values()))

    def test_retry_overflow_fails_keeps_weights_and_step(self):
        t = Trainer(init_scale=1.0)
        # 极大倍数：减半后依然溢出。每轮溢出都按规则减半，共减两次
        huge = FP16_MAX * 1e6
        t.set_scale(huge)
        w0, b0, s0 = t.w.copy(), t.b, t.step
        with np.errstate(over="ignore"):
            r = t.begin_step(hold_worker=None)
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["attempt_no"], 2)
        np.testing.assert_array_equal(t.w, w0)
        self.assertEqual(t.b, b0)
        self.assertEqual(t.step, s0)
        # 权重/步数照旧；两次溢出各减半一次
        self.assertAlmostEqual(t.scale, huge / 4)


class TestHeldAndLateGradient(unittest.TestCase):
    def test_held_first_round_blocks_until_release(self):
        t = Trainer(init_scale=1.0)
        r = t.begin_step(hold_worker=0)
        self.assertEqual(r["status"], "held")
        self.assertEqual(t.state, "held")
        # 暂扣期间不能开新步、不能改倍数
        with self.assertRaises(ValueError):
            t.begin_step(hold_worker=None)
        with self.assertRaises(ValueError):
            t.set_scale(2.0)
        rel = t.release()
        self.assertEqual(rel["status"], "updated")
        self.assertEqual(t.state, "idle")
        self.assertEqual(t.step, 1)

    def test_late_first_round_gradient_rejected(self):
        t = Trainer(init_scale=1.0)
        diag = t.diagnostic()
        g_max = max(v["max_abs"] for v in diag["workers"].values())
        t.set_scale(1.5 * FP16_MAX / g_max)
        with np.errstate(over="ignore"):
            t.begin_step(hold_worker=1)          # 首轮暂扣工作者 1
            t.release()                          # 首轮溢出 → 减半重算，进入尝试 2
        self.assertEqual(t.attempt_no, 2)
        # 首轮梯度此时“迟到”
        late = t.release_late(attempt_no=1)
        self.assertEqual(late["status"], "late_rejected")
        self.assertEqual(late["stale_attempt_no"], 1)
        # 迟到不改变任何东西，仍处于尝试 2 暂扣
        self.assertEqual(t.state, "held")
        self.assertEqual(t.attempt_no, 2)
        # 放行尝试 2 → 更新
        rel = t.release()
        self.assertEqual(rel["status"], "updated")
        self.assertEqual(t.step, 1)
        self.assertTrue(all(res.finite for res in t.attempts[2].values()))

    def test_late_with_current_attempt_is_rejected_by_api_guard(self):
        t = Trainer(init_scale=1.0)
        t.begin_step(hold_worker=0)
        with self.assertRaises(ValueError):
            t.release_late(attempt_no=1)  # 当前就是尝试 1，不允许当作迟到

    def test_cancel_step_keeps_everything(self):
        t = Trainer(init_scale=1.0)
        w0, b0, s0, scale0 = t.w.copy(), t.b, t.step, t.scale
        t.begin_step(hold_worker=0)
        c = t.cancel_step()
        self.assertEqual(c["status"], "cancelled")
        np.testing.assert_array_equal(t.w, w0)
        self.assertEqual(t.b, b0)
        self.assertEqual(t.step, s0)
        self.assertEqual(t.scale, scale0)
        self.assertEqual(t.state, "idle")
        self.assertEqual(t.attempts, {})


class TestUpdateMath(unittest.TestCase):
    def test_sgd_matches_manual_fp32_reduction(self):
        """两路 FP16 缩放结果 → FP32 还原 → 平均 → SGD，结果与手工计算一致。"""
        from app.classifier import unscale_fp16
        t = Trainer(init_scale=128.0, lr=0.3)
        t.begin_step(hold_worker=None)
        # 手工还原第一轮的更新量
        res = t.attempts[1]
        avg_w = np.zeros(2)
        avg_b = 0.0
        for r in res.values():
            uw, ub = unscale_fp16(r.scaled_w, r.scaled_b, 128.0)
            avg_w += uw
            avg_b += ub
        avg_w /= 2
        avg_b /= 2
        expected_w = np.zeros(2) - 0.3 * avg_w
        expected_b = 0.0 - 0.3 * avg_b
        np.testing.assert_allclose(t.w, expected_w, rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(t.b, expected_b, places=12)

    def test_loss_decreases_over_steps(self):
        t = Trainer(init_scale=1.0, lr=0.8)
        losses = [t.snapshot()["loss"]]
        for _ in range(15):
            t.begin_step(hold_worker=None)
            losses.append(t.snapshot()["loss"])
        self.assertLess(losses[-1], losses[0])
        self.assertEqual(t.step, 15)

    def test_reset_restores_initial_state(self):
        t = Trainer(init_scale=1.0)
        for _ in range(3):
            t.begin_step(hold_worker=None)
        t.set_scale(42.0)
        t.reset()
        np.testing.assert_array_equal(t.w, t.init_w)
        self.assertEqual(t.b, t.init_b)
        self.assertEqual(t.step, 0)
        self.assertEqual(t.scale, t.init_scale)
        self.assertEqual(t.state, "idle")


class TestWorkerGradient(unittest.TestCase):
    def test_shard_gradients_shapes_and_finite(self):
        t = Trainer()
        for wid, (sx, sy) in t.shards.items():
            gw, gb = shard_avg_gradient(sx, sy, t.w, t.b)
            self.assertEqual(gw.shape, (2,))
            self.assertTrue(np.isfinite(gw).all())
            self.assertTrue(np.isfinite(gb))


if __name__ == "__main__":
    unittest.main()
