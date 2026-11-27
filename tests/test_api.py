# -*- coding: utf-8 -*-
"""端到端 HTTP 冒烟测试：走 Flask test_client，模拟网页上的完整操作序列。"""
import unittest

from app.web import create_app


class ApiSmokeTest(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def get(self, path):
        r = self.client.get(path)
        self.assertEqual(r.status_code, 200, r.data)
        return r.get_json()

    def post(self, path, body=None):
        r = self.client.post(path, json=body or {})
        data = r.get_json()
        self.assertEqual(r.status_code, 200, data)
        self.assertTrue(data["ok"], data)
        return data

    def test_index_and_basic_gets(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        state = self.get("/api/state")
        self.assertEqual(state["step"], 0)
        self.assertEqual(state["shard_sizes"], {"0": 24, "1": 24})
        ds = self.get("/api/dataset")
        self.assertEqual(len(ds["rows"]), 8)
        diag = self.get("/api/diagnostic")
        self.assertIn("suggested_scale", diag)

    def test_full_demo_flow_late_rejected_then_updated(self):
        diag = self.get("/api/diagnostic")
        scale = diag["suggested_scale"]
        self.post("/api/config/scale", {"scale": scale})

        # 首轮：暂扣工作者 0
        held = self.post("/api/train/step", {"hold_worker": 0})
        self.assertEqual(held["result"]["status"], "held")
        self.assertEqual(held["state"], "held")

        # 暂扣期间禁止开新步
        bad = self.client.post("/api/train/step", json={}).get_json()
        self.assertFalse(bad["ok"])

        # 放行首轮 -> 溢出 -> 减半重算进入尝试 2（继续暂扣）
        rel1 = self.post("/api/train/release")
        self.assertEqual(rel1["result"]["status"], "held")
        self.assertEqual(rel1["attempt_no"], 2)
        self.assertAlmostEqual(rel1["scale"], scale / 2)

        # 首轮梯度迟到 -> 拒收
        late = self.post("/api/train/late", {"attempt_no": 1})
        self.assertEqual(late["result"]["status"], "late_rejected")

        # 放行尝试 2 -> 更新成功
        rel2 = self.post("/api/train/release")
        self.assertEqual(rel2["result"]["status"], "updated")
        self.assertEqual(rel2["step"], 1)
        self.assertEqual(rel2["state"], "idle")

    def test_failed_step_keeps_step_and_weights(self):
        state0 = self.get("/api/state")
        self.post("/api/config/scale", {"scale": 6.5e10})
        failed = self.post("/api/train/step")
        self.assertEqual(failed["result"]["status"], "failed")
        self.assertEqual(failed["step"], 0)
        self.assertEqual(failed["weights"], state0["weights"])

    def test_sync_steps_decrease_loss_and_reset(self):
        self.post("/api/config/scale", {"scale": 1.0})
        first = self.post("/api/train/step")
        self.assertEqual(first["step"], 1)
        for _ in range(9):
            self.post("/api/train/step")
        s = self.get("/api/state")
        self.assertEqual(s["step"], 10)
        self.assertLess(s["loss"], 0.6931)
        reset = self.post("/api/reset")
        self.assertEqual(reset["step"], 0)
        self.assertEqual(reset["weights"], {"w": [0.0, 0.0], "b": 0.0})

    def test_cancel_flow(self):
        self.post("/api/train/step", {"hold_worker": 1})
        c = self.post("/api/train/cancel")
        self.assertEqual(c["result"]["status"], "cancelled")
        self.assertEqual(c["state"], "idle")
        self.assertEqual(c["step"], 0)

    def test_invalid_scale_rejected(self):
        r = self.client.post("/api/config/scale", json={"scale": -3}).get_json()
        self.assertFalse(r["ok"])


if __name__ == "__main__":
    unittest.main()


class BatchApiTest(unittest.TestCase):
    """连跑批次的 HTTP 接口：提交、查进度、幂等重送、改步数冲突、忙。"""

    def setUp(self):
        from app import web
        # 每个用例独立应用；放慢每步，便于观察 running 与忙状态
        self.app = web.create_app()
        self.client = self.app.test_client()
        self._patch_delay()

    def _patch_delay(self):
        for cell in self.app.view_functions.values():
            closure = getattr(cell, "__closure__", None) or ()
            for c in closure:
                v = c.cell_contents
                if type(v).__name__ == "Trainer":
                    v.batch_step_delay = 0.02

    def post(self, path, body=None, expect=200):
        r = self.client.post(path, json=body or {})
        data = r.get_json()
        self.assertEqual(r.status_code, expect, data)
        return data

    def get(self, path, expect=200):
        r = self.client.get(path)
        data = r.get_json()
        self.assertEqual(r.status_code, expect, data)
        return data

    def _wait(self, commit_id):
        import time
        for _ in range(500):
            d = self.get(f"/api/train/batch/{commit_id}")
            if d["batch"]["status"] != "running":
                return d["batch"]
            time.sleep(0.01)
        self.fail("批次超时")

    def test_batch_endpoint_completes(self):
        d = self.post("/api/train/batch", {"commit_id": "api-1", "steps": 5})
        self.assertTrue(d["ok"])
        self.assertTrue(d["created"])
        self.assertIn(d["batch"]["status"], ("running", "completed"))
        final = self._wait("api-1")
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["completed_steps"], 5)
        self.assertEqual(final["step"], 5)

    def test_batch_steps_validation(self):
        for bad in (1, 101):
            d = self.post("/api/train/batch", {"commit_id": "bad", "steps": bad},
                          expect=400)
            self.assertFalse(d["ok"])
        d = self.post("/api/train/batch", {"commit_id": "bad", "steps": "5"},
                      expect=400)
        self.assertFalse(d["ok"])
        d = self.post("/api/train/batch", {"steps": 5}, expect=400)
        self.assertFalse(d["ok"])

    def test_batch_replay_and_conflict_http(self):
        self.post("/api/train/batch", {"commit_id": "api-dup", "steps": 4})
        again = self.post("/api/train/batch", {"commit_id": "api-dup", "steps": 4})
        self.assertFalse(again["created"])
        final = self._wait("api-dup")
        self.assertEqual(final["step"], 4)
        replay = self.post("/api/train/batch", {"commit_id": "api-dup", "steps": 4})
        self.assertFalse(replay["created"])
        self.assertEqual(replay["batch"]["status"], "completed")
        self.assertEqual(replay["batch"]["step"], final["step"])
        conflict = self.post("/api/train/batch",
                             {"commit_id": "api-dup", "steps": 5}, expect=409)
        self.assertFalse(conflict["ok"])

    def test_busy_and_held_rejections_http(self):
        self.post("/api/train/batch", {"commit_id": "api-busy", "steps": 10})
        # 连跑期间单步/调参/重置 → 409
        self.post("/api/train/step", {}, expect=409)
        self.post("/api/config/scale", {"scale": 2}, expect=409)
        self.post("/api/config/lr", {"lr": 0.1}, expect=409)
        self.post("/api/reset", {}, expect=409)
        self._wait("api-busy")

        # 暂扣梯度未放行 → 拒绝开批
        held = self.post("/api/train/step", {"hold_worker": 0})
        self.assertEqual(held["state"], "held")
        d = self.post("/api/train/batch", {"commit_id": "api-held", "steps": 2},
                      expect=409)
        self.assertFalse(d["ok"])
        self.post("/api/train/cancel")

    def test_batch_failure_stop_reason_over_http(self):
        self.post("/api/config/scale", {"scale": 1e9})
        self.post("/api/train/batch", {"commit_id": "api-fail", "steps": 3})
        final = self._wait("api-fail")
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["stop_code"], "step_failed")
        self.assertIn("溢出", final["stop_reason"])
        self.assertEqual(final["step"], 0)
        self.assertEqual(final["scale"], 1e9 / 4)

    def test_unknown_batch_404(self):
        self.get("/api/train/batch/nope", expect=404)

    def test_offline_browser_does_not_stop_training(self):
        """提交后不再发起任何请求（模拟浏览器断线），批次仍会推进到终态。"""
        import time
        self.post("/api/train/batch", {"commit_id": "api-offline", "steps": 6})
        time.sleep(0.6)
        final = self._wait("api-offline")
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["step"], 6)
