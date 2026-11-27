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
