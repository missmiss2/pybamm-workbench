"""Create a portable research record with a runnable copy of the solver."""

import json
import html
import re
from contextlib import closing
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

import battery
import research


def diagnostics(result, plan) -> list[str]:
    data = result.data
    issues = []
    if len(data) < 2 or not np.isfinite(data.to_numpy()).all():
        return ["采样不足或存在非有限值"]
    if data.time_s.iloc[0] != 0 or (data.time_s.diff().dropna() <= 0).any():
        issues.append("时间轴未从零开始或未严格递增")
    if (data.current_a <= 0).any() or not np.allclose(data.current_a, data.current_a.iloc[0]):
        issues.append("电流偏离恒流放电设定")
    if not np.allclose(data.capacity_ah, data.current_a * data.time_s / 3600, atol=1e-8):
        issues.append("放电容量与电流时间积分不一致")
    if (data.energy_wh.diff().dropna() < -1e-9).any():
        issues.append("累计放电能量出现下降")
    if "Minimum voltage" in result.termination:
        if abs(data.voltage_v.iloc[-1] - plan.cutoff_v) > 0.001:
            issues.append("末端电压与截止设定相差超过 1 mV")
    elif result.termination == "final time":
        if not np.isclose(data.time_s.iloc[-1], plan.duration_min * 60):
            issues.append("终止时刻与最长时长不一致")
    else:
        issues.append("请复核求解终止事件")
    return issues


def summary(run):
    rows = []
    for result in run.results:
        end = result.data.iloc[-1]
        reason = result.termination
        if "Minimum voltage" in reason:
            reason = "达到截止电压"
        elif reason == "final time":
            reason = "达到最长时长"
        rows.append({
            "倍率 / C": result.rate, "放电时长 / min": round(end.time_s / 60, 2),
            "容量 / Ah": round(end.capacity_ah, 5), "能量 / Wh": round(end.energy_wh, 5),
            "末端电压 / V": round(end.voltage_v, 4),
            "峰值温度 / °C": round(result.data.temperature_c.max(), 2),
            "建模与求解 / s": round(result.runtime_s, 3) if result.runtime_s is not None else None,
            "终止原因": reason, "数据检查": "，".join(diagnostics(result, run.plan)) or "通过",
        })
    return rows


def plain(value) -> str:
    """Keep user text on one line and escape Markdown syntax in exported reports."""
    text = html.escape(" ".join(str(value).split()), quote=False)
    return re.sub(r"([\\\[\]()*_`#!|~])", r"\\\1", text)


def report(run, entries) -> str:
    plan = run.plan
    initial = "参数集初始状态" if plan.initial_from_parameters else f"{plan.initial_soc_pct:g}% SOC"
    lines = [
        f"# {plain(run.title)}", "", f"记录 #{run.record_id} · {run.created_at} · PyBaMM {run.version}",
        "", "## 研究目标与配置", "", plain(run.objective or run.request),
        "", f"{plan.model} · {plan.cell} · {battery.THERMAL[plan.thermal]} · {initial}",
        f"初始及环境温度 {plan.temperature_c:g} °C，截止 {plan.cutoff_v:g} V，最长 {plan.duration_min:g} min。",
    ]
    if run.parent_id:
        lines.append(f"基于记录 #{run.parent_id} 创建。")
    for name, value in plan.geometry_um:
        lines.append(f"{name}改为 {value:g} μm。")
    lines.extend(["", "## 仿真结果", ""])
    for row in summary(run):
        lines.append("- " + " · ".join(f"{key} {value}" for key, value in row.items() if value is not None))
    for failure in run.failures:
        lines.append(f"- {failure['rate']:g}C 求解失败。{plain(failure['error'])}")
    lines.extend(["", "## 实测电压验证", ""])
    if not entries:
        lines.append("本次运行尚无归档的实测对照。")
    for item in entries:
        m = item.metrics
        limit = f"目标 ≤ {item.threshold:g} mV" if item.threshold else "未设置 RMSE 目标"
        lines.extend([
            f"### {item.rate:g}C · {item.purpose} · 对照 #{item.entry_id}", "",
            f"{plain(item.source)} · {item.created}", "",
            f"覆盖 {m['used']}/{m['total']} 个实测点，区间 {m['start_s']:.3f}–{m['end_s']:.3f} s。",
            f"RMSE {m['rmse_mv']:.2f} mV，MAE {m['mae_mv']:.2f} mV，平均偏差 {m['bias_mv']:+.2f} mV。",
            f"最大绝对误差 {m['max_abs_mv']:.2f} mV，出现在 {m['peak_time_s']:.2f} s。",
            f"{limit}。{m['verdict']}。", "",
        ])
    if entries:
        lines.append("在重叠区间将仿真端电压线性插值到实测时刻。残差为仿真减实测，每个采样点等权。")
    lines.extend(["", "## 运行提示与参考来源", ""])
    lines.extend(f"- {plain(note)}" for note in run.checks)
    for ref in run.evidence:
        page = f" 第 {ref['page']} 页" if ref.get("page") else ""
        lines.append(f"- {plain(ref['title'])}{page} {plain(ref.get('source', ''))}")
    return "\n".join(lines)


REPLAY = '''"""Run with Python after installing requirements.txt in this directory."""
import json
from pathlib import Path

import pandas as pd
import battery


root = Path(__file__).resolve().parent
record = json.loads((root / "run.json").read_text(encoding="utf-8"))
if battery.pybamm.__version__ != record["pybamm_version"]:
    raise RuntimeError("Install the archived PyBaMM version in requirements.txt.")
settings = record["plan"]
if settings["cell"].startswith("BPX-"):
    cell = battery.import_bpx((root / "cell.json").read_bytes(), "Archived BPX", "cell.json")
    if cell != settings["cell"]:
        raise ValueError("The BPX file does not match the archived cell.")
plan = battery.Plan(**settings)
curves = []
for item in record["results"]:
    result = battery.solve(plan, item["rate"])
    print(result.rate, result.termination, result.data.voltage_v.iloc[-1])
    curves.append(result.data)
if curves:
    pd.concat(curves, ignore_index=True).to_csv(root / "replayed.csv", index=False)
'''


def bundle(run, entries, path: Path = research.RUNS_DB) -> bytes:
    with closing(research.connect(path)) as db:
        row = db.execute("SELECT solver_source, bpx FROM reproducibility WHERE run_id=?",
                         (run.record_id,)).fetchone()
    if row:
        source, bpx = row
    else:
        source = Path(battery.__file__).read_text(encoding="utf-8")
        bpx = battery.read_bpx(run.plan.cell) if run.plan.cell.startswith("BPX-") else None
    out = BytesIO()
    with ZipFile(out, "w", ZIP_DEFLATED) as package:
        package.writestr("report.md", report(run, entries))
        package.writestr("run.json", run.json())
        if run.results:
            package.writestr("simulation.csv", run.csv())
        package.writestr("battery.py", source)
        package.writestr("replay.py", REPLAY)
        package.writestr("requirements.txt", f"pybamm[bpx]=={run.version}\npandas>=2.2,<4\n")
        if bpx:
            package.writestr("cell.json", bpx)
        instructions = (
            "包含可执行脚本、研究记录和可能的实测数据。仅运行来源可信并经检查的脚本。\n"
            "在解压目录中使用 Python 3.12 运行以下命令。\n"
            "python -m pip install -r requirements.txt\npython replay.py\n"
            "成功工况会重新求解并写入 replayed.csv。原始结果见 simulation.csv。\n"
            "各倍率的源方程、子模型和有效参数见 run.json 中的 model_info。\n"
        )
        if not row:
            instructions += "旧记录未保存当时的模型快照，复现脚本由当前版本按历史配置重建。\n"
        package.writestr("README.txt", instructions)
        for item in entries:
            prefix = f"validation/{item.entry_id}/"
            package.writestr(prefix + "metrics.json", json.dumps(item.summary(), ensure_ascii=False, indent=2))
            package.writestr(prefix + "measured.csv", item.measured.to_csv(index=False))
            package.writestr(prefix + "residuals.csv", item.aligned.to_csv(index=False))
    return out.getvalue()
