"""Offline regression tests. All writes use temporary directories."""

from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from importlib import import_module
from unittest.mock import patch

import pandas as pd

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
