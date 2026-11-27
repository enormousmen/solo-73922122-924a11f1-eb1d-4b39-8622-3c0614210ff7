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


class TestBatchRun(unittest.TestCase):
    """连跑批次：多步一次提交、失败即停、幂等重送、并发拒绝。"""

    def _wait(self, t, commit_id, timeout=5.0):
        import time
        end = time.time() + timeout
        while time.time() < end:
            b = t.get_batch(commit_id)
            if b["status"] != "running":
                return b
            time.sleep(0.005)
        self.fail(f"批次 {commit_id} 超时未结束")

    def test_batch_completes_all_steps_and_keeps_scale(self):
        t = Trainer(init_scale=1.0, lr=0.5)
        r = t.start_batch("batch-ok", 5)
        self.assertTrue(r["created"])
        self.assertIn(r["batch"]["status"], ("running", "completed"))
        final = self._wait(t, "batch-ok")
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["completed_steps"], 5)
        self.assertEqual(final["step"], 5)
        self.assertEqual(final["stop_code"], "completed")
        self.assertEqual(len(final["steps"]), 5)
        self.assertTrue(all(s["status"] == "updated" for s in final["steps"]))
        # 每步沿用上一步的倍数（未触发溢出时倍数不变）
        self.assertEqual(final["scale"], 1.0)
        # 步数与权重对得上：5 步就是两次手工同步步的累加
        ref = Trainer(init_scale=1.0, lr=0.5)
        for _ in range(5):
            ref.begin_step(hold_worker=None)
        np.testing.assert_allclose(t.w, ref.w, rtol=0, atol=1e-12)
        self.assertEqual(t.step, ref.step)

    def test_batch_overflow_halves_scale_and_continues(self):
        t = Trainer(init_scale=1.0)
        diag = t.diagnostic()
        g_max = max(v["max_abs"] for v in diag["workers"].values())
        scale = 1.5 * FP16_MAX / g_max
        t.set_scale(scale)
        t.start_batch("batch-overflow", 2)
        with np.errstate(over="ignore"):
            final = self._wait(t, "batch-overflow")
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["completed_steps"], 2)
        # 第一步溢出减半，第二步沿用减半后的倍数
        self.assertAlmostEqual(final["steps"][0]["scale_before"], scale)
        self.assertAlmostEqual(final["steps"][0]["scale_after"], scale / 2)
        self.assertAlmostEqual(final["steps"][1]["scale_before"], scale / 2)
        self.assertAlmostEqual(final["scale"], scale / 2)
        self.assertEqual(final["step"], 2)

    def test_batch_stops_on_failure_keeping_progress(self):
        t = Trainer(init_scale=1e9, lr=0.5)   # 首步两次尝试都溢出
        w0, b0 = t.w.copy(), t.b
        t.start_batch("batch-fail", 4)
        with np.errstate(over="ignore"):
            final = self._wait(t, "batch-fail")
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["stop_code"], "step_failed")
        self.assertEqual(final["completed_steps"], 0)
        self.assertEqual(final["step"], 0)
        np.testing.assert_array_equal(t.w, w0)
        self.assertEqual(t.b, b0)
        # 失败步留下了两次减半后的倍数
        self.assertEqual(final["scale"], 1e9 / 4)
        self.assertIn("溢出", final["stop_reason"])
        # 失败后可以继续操作（不再忙）
        t.set_scale(1.0)
        t.begin_step(hold_worker=None)
        self.assertEqual(t.step, 1)

    def test_batch_failure_after_some_steps_keeps_earlier_steps(self):
        """第一步成功、后续因倍数异常失败：保留已完成步数与权重。"""
        t = Trainer(init_scale=1.0, lr=0.5)
        t.start_batch("batch-mixed", 3)
        self._wait(t, "batch-mixed")
        step_after_batch = t.step
        self.assertEqual(step_after_batch, 3)
        # 用极大的倍数开第二个批次：第一步即失败，不改变已有步数与权重
        t.set_scale(1e9)
        w_before, b_before = t.w.copy(), t.b
        t.start_batch("batch-mixed-2", 3)
        with np.errstate(over="ignore"):
            final = self._wait(t, "batch-mixed-2")
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["completed_steps"], 0)
        self.assertEqual(t.step, step_after_batch)
        np.testing.assert_array_equal(t.w, w_before)
        self.assertEqual(t.b, b_before)
        self.assertEqual(final["scale"], 1e9 / 4)

    def test_same_commit_and_steps_is_idempotent(self):
        t = Trainer(init_scale=1.0, batch_step_delay=0.02)
        first = t.start_batch("dup", 6)
        self.assertTrue(first["created"])
        # 运行中重送：返回原批次进度，不新增训练
        again = t.start_batch("dup", 6)
        self.assertFalse(again["created"])
        self.assertEqual(again["batch"]["requested_steps"], 6)
        final = self._wait(t, "dup")
        # 结束后重送：返回终态
        replay = t.start_batch("dup", 6)
        self.assertFalse(replay["created"])
        self.assertEqual(replay["batch"]["status"], "completed")
        self.assertEqual(replay["batch"]["step"], final["step"])
        self.assertEqual(t.step, 6)   # 没有被重复执行

    def test_same_commit_different_steps_conflicts(self):
        t = Trainer(init_scale=1.0)
        t.start_batch("conflict", 3)
        self._wait(t, "conflict")
        from app.trainer import BatchConflict
        with self.assertRaises(BatchConflict):
            t.start_batch("conflict", 4)

    def test_batch_rejected_while_gradient_held(self):
        from app.trainer import TrainerBusy
        t = Trainer(init_scale=1.0)
        t.begin_step(hold_worker=0)
        with self.assertRaises(TrainerBusy):
            t.start_batch("held-batch", 2)
        t.cancel_step()
        t.start_batch("held-batch", 2)
        self._wait(t, "held-batch")

    def test_other_actions_busy_during_batch(self):
        from app.trainer import TrainerBusy
        t = Trainer(init_scale=1.0, batch_step_delay=0.05)
        t.start_batch("busy", 10)
        for call in (lambda: t.begin_step(hold_worker=None),
                     lambda: t.begin_step(hold_worker=0),
                     lambda: t.release(),
                     lambda: t.release_late(1),
                     lambda: t.cancel_step(),
                     lambda: t.set_scale(2.0),
                     lambda: t.set_lr(0.1),
                     t.reset):
            with self.assertRaises(TrainerBusy):
                call()
        self._wait(t, "busy", timeout=10)
        # 结束后恢复可用
        t.set_scale(2.0)
        self.assertEqual(t.scale, 2.0)

    def test_batch_progress_is_consistent(self):
        t = Trainer(init_scale=1.0, batch_step_delay=0.03)
        t.start_batch("consistent", 8)
        import time
        for _ in range(20):
            b = t.get_batch("consistent")
            if b["status"] != "running":
                break
            # 进度、累计步数、权重、倍数必须来自同一状态：
            # 累计步数 = 起始步数 + 本批完成数
            self.assertEqual(b["step"], b["start_step"] + b["completed_steps"])
            self.assertEqual(len(b["steps"]), b["completed_steps"])
            if b["steps"]:
                last = b["steps"][-1]
                self.assertEqual(last["step_after"], b["step"])
                self.assertEqual(last["weights_after"], b["weights"])
                self.assertAlmostEqual(last["scale_after"], b["scale"])
            time.sleep(0.02)
        final = self._wait(t, "consistent")
        self.assertEqual(final["step"], final["start_step"] + 8)

    def test_unknown_commit_raises(self):
        from app.trainer import BatchNotFound
        with self.assertRaises(BatchNotFound):
            Trainer().get_batch("missing")

    def test_batch_steps_bounds(self):
        t = Trainer()
        for bad in (1, 0, -1, 101, 1000):
            with self.assertRaises(ValueError):
                t.start_batch(f"bad-{bad}", bad)
        self.assertEqual(t.step, 0)


class TestBatchMidRunFailure(unittest.TestCase):
    """批内第 2 步失败：已提交的第 1 步保留，后续不再执行。"""

    def test_failure_after_first_step_keeps_committed_state(self):
        from unittest import mock
        import app.trainer as trainer_mod
        import time

        real = trainer_mod.scale_to_fp16
        calls = {"n": 0}

        def flaky(grad_w, grad_b, scale):
            calls["n"] += 1
            sw, sb, finite = real(grad_w, grad_b, scale)
            # 每步首轮 2 次调用；从第 3 次调用（第 2 步首轮）起强制溢出
            if calls["n"] > 2:
                return sw, sb, False
            return sw, sb, finite

        t = Trainer(init_scale=1.0, lr=0.5)
        with mock.patch.object(trainer_mod, "scale_to_fp16", side_effect=flaky):
            t.start_batch("mid-fail", 5)
            end = time.time() + 5
            while time.time() < end:
                b = t.get_batch("mid-fail")
                if b["status"] != "running":
                    break
                time.sleep(0.005)
        self.assertEqual(b["status"], "failed")
        self.assertEqual(b["stop_code"], "step_failed")
        self.assertEqual(b["completed_steps"], 1)
        self.assertEqual(b["step"], 1)                 # 只提交了 1 步
        self.assertEqual(len(b["steps"]), 2)           # 1 成功 + 1 失败
        self.assertEqual(b["steps"][0]["status"], "updated")
        self.assertEqual(b["steps"][1]["status"], "failed")
        # 失败步两次溢出 → 倍数减半两次；权重与步数保持第 1 步结束时
        self.assertEqual(b["scale"], 0.25)
        self.assertEqual(b["weights"], b["steps"][0]["weights_after"])
        self.assertEqual(b["step"], b["steps"][0]["step_after"])
        # 失败步不推进步数，且之后没有第 3 步
        self.assertEqual(b["steps"][1]["step_after"], 1)
        self.assertEqual(t.step, 1)
        # 权重与只跑一步的参照一致
        ref = Trainer(init_scale=1.0, lr=0.5)
        ref.begin_step(hold_worker=None)
        np.testing.assert_allclose(t.w, ref.w, rtol=0, atol=1e-12)
