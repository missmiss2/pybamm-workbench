"""Offline regression tests. All writes use temporary directories."""

from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import unittest
from importlib import import_module
from unittest.mock import MagicMock, patch

import pandas as pd

import ai_planner
import ai_ui
import archive
import battery
import knowledge
import research
from workbench_start import disable_pillow_image_math


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "test.sqlite3"
        self.plan = battery.Plan("SPM", "Chen2020", (1.0,), 25, 100, 2.8, 1)
        self.curve = battery.DischargeRun(1.0, pd.DataFrame({
            "time_s": [0., 10.], "voltage_v": [4., 3.], "current_a": [5., 5.],
        }), "final time")
        self.record = research.ResearchRun.record("sample", "", self.plan, [self.curve], [], [], [])
        self.data = b"time_s,voltage_v,c_rate\n0,3.9,1\n5,3.6,1\n"

    def test_pillow_image_math_block(self):
        with patch.dict(sys.modules):
            disable_pillow_image_math()
            disable_pillow_image_math()
            for module in ("PIL.ImageMath", "PIL._imagingmath"):
                with self.subTest(module=module), self.assertRaises(ModuleNotFoundError):
                    import_module(module)

    def test_pillow_guard_refuses_preloaded_module(self):
        with patch.dict(sys.modules, {"PIL._imagingmath": object()}):
            with self.assertRaises(RuntimeError):
                disable_pillow_image_math()

    def test_ai_draft_converts_current_and_uses_lab_limit(self):
        raw = {"status": "ready", "message": "一组恒流放电", "plan": {
            "mode": "constant_current_discharge", "cell": "Chen2020",
            "loads": [2.5, 10], "load_unit": "A", "cutoff_v": 2.8,
        }}
        draft = ai_planner.decode_draft(json.dumps(raw))
        self.assertEqual(draft.plan.rates, (0.5, 2.0))
        self.assertEqual(draft.plan.model, "DFN")
        self.assertIn("初始 SOC", draft.assumed)
        rule = knowledge.RateRule("Chen2020", 1.5, "临时实验记录")
        self.assertIn("1.5C", knowledge.check_plan(draft.plan, rule)[0][0])
        self.assertEqual(knowledge.check_plan(draft.plan, None)[0], [])

    def test_ai_revision_keeps_unedited_conditions(self):
        base = replace(self.plan, thermal="lumped", rates=(0.5, 1.), temperature_c=35.,
                       initial_soc_pct=83., cutoff_v=3., duration_min=70.,
                       geometry_um=(("负极厚度", 78.),))
        raw = {"status": "ready", "message": "控制工况，切换模型", "plan": {
            "mode": "constant_current_discharge", "model": "DFN",
        }}
        draft = ai_planner.decode_draft(json.dumps(raw), base)
        self.assertEqual(draft.plan, replace(base, model="DFN"))

    def test_ai_review_uses_aggregates(self):
        content = json.dumps({"summary": "重叠覆盖不足", "observations": ["仅比较共同点"],
                              "next_steps": ["补齐截止条件"]})
        with patch("ai_planner.complete_json", return_value=content) as complete:
            review = ai_planner.request_review(
                "OpenAI", "gpt-4.1-mini", "unit-" + "credential", "实测验证", "",
                {"RMSE / mV": 32, "覆盖": "6/10"}, [],
            )
        self.assertEqual(review.next_steps, ("补齐截止条件",))
        self.assertIn("校准与独立验证必须区分", complete.call_args.args[3])
        self.assertIn("未设验收阈值时仍可解读已计算的误差", complete.call_args.args[3])

    def test_ai_invalid_response_is_rejected(self):
        plan = {"mode": "constant_current_discharge", "cell": "Chen2020",
                "loads": [1], "load_unit": "C"}
        for changes in ({"loads": [True]}, {"loads": [float("nan")]}, {"mode": "pulse"},
                        {"python": "test"}, {"cell": "custom"}, {"thermal": []}):
            payload = {"status": "ready", "message": "草案", "plan": plan | changes}
            with self.subTest(changes=changes), self.assertRaises(ai_planner.PlannerError):
                ai_planner.decode_draft(json.dumps(payload))
        draft = ai_planner.decode_draft('{"status":"clarify","message":"请给电流或倍率","plan":null}')
        self.assertIsNone(draft.plan)

    def test_bailian_routes_by_task_and_respects_manual_model(self):
        automatic = ai_ui.Settings("阿里云百炼", None, "")
        for task in ("工况草案", "模型选型", "知识与规则", "仿真数据", "模型详情"):
            with self.subTest(task=task):
                self.assertEqual(automatic.model_for(task), "qwen-flash")
        for task in ("实测验证", "版本对比", "下一版工况", "研究报告"):
            with self.subTest(task=task):
                self.assertEqual(automatic.model_for(task), "qwen3.7-plus")
        manual = replace(automatic, model="qwen-flash")
        self.assertEqual(manual.model_for("研究报告"), "qwen-flash")
        self.assertEqual(ai_ui.Settings("OpenAI", "gpt-4.1-mini", "").model_for("研究报告"), "gpt-4.1-mini")

    def test_bailian_workspace_endpoint(self):
        base = "https://example.cn-beijing.maas.aliyuncs.com"
        for path in ("", "/api/v1", "/compatible-mode/v1/"):
            self.assertEqual(ai_planner.bailian_chat_url(base + path),
                             base + "/compatible-mode/v1/chat/completions")
        for url in (base + ".example.com", base + "/api/v1?token=test", base.replace("https", "http"),
                    "https://example@cn-beijing.maas.aliyuncs.com", "https://localhost"):
            with self.subTest(url=url), self.assertRaises(ai_planner.PlannerError):
                ai_planner.bailian_chat_url(url)

    def test_ai_uses_only_chosen_provider_and_sanitizes_api_errors(self):
        fake_secret = "unit-" + "credential"
        remote = MagicMock()
        response = remote.post.return_value.__enter__.return_value
        response.status_code = 401
        with patch("ai_planner.requests.Session") as get_session:
            get_session.return_value.__enter__.return_value = remote
            with self.assertRaises(ai_planner.PlannerError) as err:
                ai_planner.request_draft("DeepSeek", "deepseek-flash", fake_secret, "恒流放电", [])
        self.assertNotIn(fake_secret, str(err.exception))
        args, kwargs = remote.post.call_args
        self.assertEqual(args, ("https://api.deepseek.com/chat/completions",))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer " + fake_secret)
        self.assertFalse(kwargs["allow_redirects"])
        self.assertNotIn(fake_secret, json.dumps(kwargs["json"]))
        response.iter_content.assert_not_called()

    def test_private_references_can_be_excluded(self):
        knowledge.ingest("private.txt", "只有本机资料找到专用检索词。".encode(), self.path)
        self.assertTrue(knowledge.search("专用检索词", path=self.path))
        self.assertFalse(knowledge.search("专用检索词", path=self.path, include_uploaded=False))

    def test_chinese_units(self):
        plan, _ = battery.parse_request("初始80% SOC，以C/2放电，30min后停止")
        self.assertEqual((plan.initial_soc_pct, plan.rates, plan.duration_min), (80, (0.5,), 30))
        self.assertEqual(battery.parse_request(battery.EXAMPLE)[0].rates, (0.5, 1., 2.))

    def test_invalid_request(self):
        for query in ("1C充放电", "C/0放电", "1C放电 2A", "1C放电3D温度场", "1C放电SOC未知"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                battery.parse_request(query)

    def test_invalid_parameters(self):
        for change in (dict(model="other"), dict(thermal="other"), dict(cell="other"),
                       dict(initial_soc_pct=0), dict(rates=(float("nan"),)), dict(cutoff_v=9)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                battery.solve(replace(self.plan, **change), 1)

    def test_bad_csv(self):
        for data in (b"0,4\n0,3", b"0,4\n1,3900", b"0,3\n1,inf", b"0,3\n1,3,1",
                     b"0,3\n-1,4", b"0,True\n1,False", b"0,3"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                research.read_voltage(b"time_s,voltage_v\n" + data, 1)
        with self.assertRaises(ValueError):
            research.read_voltage(self.data, 2)
        with self.assertRaises(ValueError):
            research.read_voltage(b"time_s,voltage_v,voltage_v\n0,3,4\n1,3,4", 1)

    def test_error_and_coverage(self):
        a = research.assess(self.curve, self.data, "fixture", "模型对照", 110)
        self.assertAlmostEqual(a.metrics["rmse_mv"], 100)
        self.assertAlmostEqual(a.metrics["bias_mv"], 0)
        partial = research.assess(self.curve, self.data + b"20,3,1\n", "fixture", "模型对照", 110)
        self.assertIn("部分覆盖", partial.metrics["verdict"])
        self.assertEqual(partial.metrics["used"], 2)

    def test_duplicate_and_independence(self):
        one, two = research.save_batch([self.record, self.record], self.path)
        self.assertEqual(research.peers(one, self.path), [two])
        a = research.assess(self.curve, self.data, "fixture", "参数标定", 0)
        entry = research.save_assessment(one, a, self.path)
        self.assertEqual(entry, research.save_assessment(one, a, self.path))
        with self.assertRaises(ValueError):
            research.save_assessment(two, replace(a, purpose="独立验证", source="renamed"), self.path)

    def test_incompatible_benchmark(self):
        a = research.assess(self.curve, self.data, "fixture", "模型对照", 0)
        other = replace(self.record, plan=replace(self.plan, initial_soc_pct=70))
        with self.assertRaises(ValueError):
            research.benchmark([self.record, other], a)

    def test_documents(self):
        text = "界面回归测试 研究记录".encode()
        self.assertEqual(knowledge.ingest("test.txt", text, self.path), 1)
        self.assertEqual(knowledge.ingest("other.txt", text, self.path), 0)
        self.assertEqual(knowledge.search("回归测试", path=self.path)[0].title, "test.txt")
        for name, data in (("a.pdf", b"plain"), ("a.txt", b"\x00"), ("a.md", b"")):
            with self.assertRaises(ValueError):
                knowledge.ingest(name, data, self.path)
        for data in (b"[]", b"{}", b'{"value":NaN}'):
            with self.assertRaises(ValueError):
                battery.import_bpx(data, "x", "x")

    def test_report_escaping(self):
        self.assertNotIn("![", archive.plain("![image](link)"))
        self.assertNotIn("<", archive.plain("<img>"))

    def test_spm(self):
        result = battery.solve(self.plan, 1)
        self.assertEqual(archive.diagnostics(result, self.plan), [])
        self.assertGreater(len(result.data), 400)


if __name__ == "__main__":
    unittest.main()
