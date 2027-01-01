"""Inspect a saved version, its simulated time series and experimental evidence."""

from dataclasses import asdict
from sqlite3 import Error as DatabaseError

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from requests.exceptions import RequestException

import archive
import knowledge
import research
from battery import MODELS, THERMAL, cell_catalog


AXES = {
    "端电压": ("voltage_v", "端电压 / V"),
    "放电容量": ("capacity_ah", "容量 / Ah"),
    "放电能量": ("energy_wh", "能量 / Wh"),
    "电芯温度": ("temperature_c", "电芯平均温度 / °C"),
    "负极表面浓度": ("negative_surface_mol_m3", "负极颗粒表面浓度 / mol·m⁻³"),
    "正极表面浓度": ("positive_surface_mol_m3", "正极颗粒表面浓度 / mol·m⁻³"),
}


def plot_points(frame, limit=2000):
    if len(frame) <= limit:
        return frame
    return frame.iloc[np.linspace(0, len(frame) - 1, limit, dtype=int)]


def curves_chart(table, column, label, group):
    groups = table.groupby(group, sort=False)
    visual = pd.concat([plot_points(data, 4800 // groups.ngroups) for _, data in groups])
    chart = alt.Chart(visual).mark_line(strokeWidth=2.3).encode(
        x=alt.X("time_s:Q", title="时间 / s"),
        y=alt.Y(f"{column}:Q", title=label, scale=alt.Scale(zero=False)),
        color=alt.Color(f"{group}:N", sort=list(dict.fromkeys(table[group]))),
        tooltip=[f"{group}:N", alt.Tooltip("time_s:Q", title="时间 / s", format=".2f"),
                 alt.Tooltip(f"{column}:Q", title=label, format=".5f")],
    ).properties(height=310)
    st.altair_chart(chart, width="stretch")
    if len(visual) < len(table):
        st.caption("图表已抽样。表格、误差计算与导出保留全部数据。")


def show_data(run):
    rows = archive.summary(run)
    with st.container(horizontal=True):
        st.metric("完成工况", f"{len(rows)} / {len(run.plan.rates)}", border=True)
        st.metric("数据检查通过", f"{sum(row['数据检查'] == '通过' for row in rows)} / {len(rows)}", border=True)
        st.metric("峰值温度", f"{max(row['峰值温度 / °C'] for row in rows):.2f} °C", border=True)
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("数据检查核对时间轴、恒流条件、容量积分、能量和终止事件。耗时为本机单次建模到求解结束的用时。")
    table = pd.concat([result.data for result in run.results], ignore_index=True)
    table["倍率"] = table.c_rate.map(lambda rate: f"{rate:g}C")
    axes = [label for label, (key, _) in AXES.items() if key in table.columns]
    view = st.segmented_control("曲线", axes, default=axes[0], key=f"axis_{run.record_id}") or axes[0]
    curves_chart(table, *AXES[view], "倍率")
    with st.expander("逐点数据与导出"):
        st.caption("时间单位为秒，电流单位为安培。浓度为沿电极厚度平均的颗粒表面浓度。")
        choices = list(table["倍率"].unique())
        selected = st.multiselect("筛选倍率", choices, default=choices, key=f"table_{run.record_id}")
        filtered = table.loc[table["倍率"].isin(selected)].drop(columns="倍率")
        st.dataframe(filtered, hide_index=True, height=350)
        st.download_button("下载筛选结果", lambda: filtered.to_csv(index=False).encode("utf-8-sig"),
                           "selected.csv", "text/csv", on_click="ignore")


def inspect_model(run):
    plan = run.plan
    st.markdown(f"**{MODELS[plan.model][0]}** · {THERMAL[plan.thermal]}")
    st.write(MODELS[plan.model][1])
    initial = "参数集初始状态" if plan.initial_from_parameters else f"{plan.initial_soc_pct:g}% SOC"
    st.write(f"{plan.cell} · {initial} · {plan.temperature_c:g} °C · 截止 {plan.cutoff_v:g} V · 最长 {plan.duration_min:g} min")
    if plan.geometry_um:
        st.text("层厚调整  " + "、".join(f"{name} {value:g} μm" for name, value in plan.geometry_um))
    for check in run.checks:
        st.text(check)
    with st.expander("初始需求与来源"):
        st.text(run.request)
        for ref in run.evidence:
            page = f" · 第 {ref['page']} 页" if ref.get("page") else ""
            st.text(ref["title"] + page)
            st.text(ref["text"])
            if ref.get("source"):
                st.text(ref["source"])
    snapshots = {result.rate: result.model_info for result in run.results if result.model_info}
    if not snapshots:
        st.info("这条记录没有保存求解时的模型快照。载入后重新运行即可生成。")
        return
    rate = st.selectbox("查看求解时的模型", list(snapshots), format_func=lambda value: f"{value:g}C",
                        key=f"snapshot_{run.record_id}")
    details = snapshots[rate]
    st.caption(f"{details['solver']} · 相对容差 {details['rtol']:g} · 绝对容差 {details['atol']:g}")
    keyword = st.text_input("检索求解参数", placeholder="例如 thickness、porosity、diffusivity")
    rows = [
        {"参数及单位": name, "数值或函数名": str(value)}
        for name, value in details["parameters"].items()
        if keyword.casefold() in name.casefold()
    ]
    st.dataframe(rows, hide_index=True, height=300)
    st.caption("这里列出传入求解模型的参数集，含部分备用参数。函数定义由对应版本的 PyBaMM 或 BPX 文件提供。")
    with st.expander("控制方程与初始条件"):
        for key, prefix in (("differential", "微分方程"), ("algebraic", "代数约束"), ("initial_conditions", "初始条件")):
            if details[key]:
                st.markdown(f"**{prefix}**")
            for name, expr in details[key].items():
                lhs = {"differential": f"d({name})/dt", "algebraic": "0", "initial_conditions": f"{name}(0)"}[key]
                st.text(name)
                st.code(f"{lhs} = {expr}", language=None, wrap_lines=True)
    with st.expander("子模型、物理选项和网格"):
        st.json({key: details[key] for key in ("submodels", "options", "mesh")})


def show_error(item):
    m = item.metrics
    with st.container(horizontal=True):
        st.metric("电压 RMSE", f"{m['rmse_mv']:.2f} mV", border=True)
        st.metric("电压 MAE", f"{m['mae_mv']:.2f} mV", border=True)
        st.metric("平均偏差", f"{m['bias_mv']:+.2f} mV", border=True)
        st.metric("实测点覆盖", f"{m['used']} / {m['total']}", border=True)
    limit = f" · RMSE 目标 ≤ {item.threshold:g} mV" if item.threshold else ""
    st.text(f"{item.source} · {item.purpose}{limit} · {m['verdict']}")
    if m["used"] < m["total"]:
        st.warning("仿真未覆盖全部实测点。请核对终止事件和时间零点，区间以外的数据未计入误差。")
    st.caption(f"在 {m['start_s']:.2f}–{m['end_s']:.2f} s 内按实测时刻线性插值，逐点等权。最大绝对误差 {m['max_abs_mv']:.2f} mV，出现在 {m['peak_time_s']:.2f} s。")
    aligned = item.aligned
    measured = alt.Chart(plot_points(item.measured)).mark_point(color="#A3541A", filled=True, size=42).encode(
        x=alt.X("time_s:Q", title="时间 / s"), y=alt.Y("voltage_v:Q", title="端电压 / V", scale=alt.Scale(zero=False)),
        tooltip=["time_s:Q", "voltage_v:Q"],
    )
    simulated = alt.Chart(plot_points(aligned)).mark_line(color="#12644D", strokeWidth=2).encode(
        x="time_s:Q", y=alt.Y("simulated_v:Q", title="端电压 / V", scale=alt.Scale(zero=False)),
    )
    st.caption("橙点为实测值，绿线为在实测时刻插值得到的仿真电压。")
    st.altair_chart((measured + simulated).properties(height=230), width="stretch")
    residuals = aligned.assign(residual_mv=1000 * aligned.residual_v)
    st.line_chart(plot_points(residuals), x="time_s", y="residual_mv", x_label="时间 / s",
                  y_label="仿真减实测 / mV", height=180)
    if len(item.measured) > 2000:
        st.caption("图表最多展示 2,000 个点。误差统计和对照表使用全部重叠采样点。")
    with st.expander("查看逐点误差"):
        st.dataframe(aligned, hide_index=True)
        st.download_button("下载对照误差 CSV", aligned.to_csv(index=False).encode("utf-8-sig"),
                           "voltage-comparison.csv", "text/csv", on_click="ignore")


@st.cache_data(max_entries=2, show_spinner=False)
def ecker_data(rate):
    return research.ecker_voltage(rate)


def validation(run, entries):
    curves = {result.rate: result for result in run.results}
    plan = run.plan
    key = str(run.record_id)
    public = (plan.cell == "Ecker2015" and plan.temperature_c == 25 and not plan.geometry_um
              and plan.thermal == "isothermal" and (plan.initial_from_parameters or plan.initial_soc_pct == 100))
    public_rates = [rate for rate in curves if public and rate in (1, 5)]
    methods = ["上传实测 CSV"]
    if public_rates:
        methods.append("Ecker 公开实测")
    if entries:
        methods.insert(0, "已存验证")
    st.session_state.setdefault(f"method_{key}", methods[0])
    method = st.segmented_control("数据来源", methods, key=f"method_{key}") or methods[0]
    if method == "已存验证":
        st.dataframe([{
            "验证": f"#{item.entry_id}", "倍率 / C": item.rate, "用途": item.purpose,
            "RMSE / mV": round(item.metrics["rmse_mv"], 2),
            "MAE / mV": round(item.metrics["mae_mv"], 2),
            "覆盖点数": f"{item.metrics['used']} / {item.metrics['total']}",
            "结果": item.metrics["verdict"],
        } for item in entries], hide_index=True)
        labels = {item.entry_id: f"#{item.entry_id} · {item.rate:g}C · {item.purpose} · {item.source}" for item in entries}
        number = st.selectbox("查看验证", list(labels), format_func=labels.get, key=f"assessment_{key}")
        item = next(item for item in entries if item.entry_id == number)
        show_error(item)
        return item
    is_public = method == "Ecker 公开实测"
    if is_public:
        st.markdown(f"[Ecker 电芯实测工况和数据来源]({knowledge.VALIDATION_GUIDE})")
        if not plan.initial_from_parameters:
            st.warning("本记录按指定 SOC 初始化，公开示例采用参数集初始浓度。解释偏差时需考虑这项差异。")
    else:
        st.caption("上传相同电芯和工况的单次放电 CSV，时间从放电开始计。必填 time_s（秒）、voltage_v（伏），可选 c_rate。")
    rate = st.selectbox("验证倍率", public_rates if is_public else list(curves),
                        format_func=lambda value: f"{value:g}C", key=f"rate_{key}_{method}")
    a, b = st.columns(2)
    purpose = a.selectbox("数据用途", ["模型对照", "参数标定", "独立验证"], key=f"purpose_{key}")
    limit = b.number_input("RMSE 目标 / mV（0 表示只统计）", min_value=0.0, step=1.0, key=f"limit_{key}")
    if purpose == "独立验证":
        st.caption("请选择未参与拟合或模型筛选的独立实验。")
    try:
        if is_public:
            source = f"Ecker 2015 · {rate:g}C · PyBaMM DataLoader · Ecker_{rate:g}C.csv"
            st.caption("仅在确认后读取 PyBaMM 数据缓存。缺失时从 GitHub 下载所选曲线并校验哈希。")
            if not st.checkbox("加载此倍率的公开数据", key=f"fetch_{key}_{rate}"):
                return
            payload = ecker_data(rate)
        else:
            uploaded = st.file_uploader("实验 CSV", type=["csv"], max_upload_size=10, key=f"file_{key}_{rate}")
            if not uploaded:
                return
            payload, source = uploaded.getvalue(), uploaded.name
        item = research.assess(curves[rate], payload, source, purpose, limit)
        if purpose == "独立验证" and any(
            old.purpose != purpose and old.measured.equals(item.measured) for old in entries
        ):
            st.warning("这条实测曲线已参与本记录的对照或标定。请更换独立数据，或调整用途。")
            return
        if st.button("保存本次验证", type="primary", icon=":material/save:"):
            number = research.save_assessment(run.record_id, item)
            st.session_state.saved_result = (key, number)
            st.rerun()
        show_error(item)
        return item
    except (OSError, DatabaseError, RequestException, ValueError) as error:
        if isinstance(error, ValueError):
            st.text(str(error))
        else:
            st.error("读取数据或保存失败。请检查网络及本地存储，也可以上传可信的实测 CSV。")


def compare_runs(run, entries, records):
    others = {n: f"#{n} · {title} · {setting}" for n, title, _, setting in records if n != run.record_id}
    if not others:
        st.caption("保存第二个版本后即可比较。")
        return
    default = research.peers(run.record_id)
    if not default and run.parent_id in others:
        default.append(run.parent_id)
    selected = st.multiselect("加入对照的版本", list(others), default=default, format_func=others.get,
                              max_selections=3, key=f"other_{run.record_id}")
    if not selected:
        return
    runs = [run] + [research.load(number) for number in selected]
    common = set.intersection(*[{result.rate for result in entry.results} for entry in runs])
    if not common:
        st.info("所选版本没有都已成功求解的共同倍率。")
        return
    rate = st.selectbox("共同倍率", sorted(common), format_func=lambda value: f"{value:g}C")
    settings, curves = [], []
    for entry in runs:
        plan = entry.plan
        label = f"#{entry.record_id} · {plan.model}"
        curve = next(result.data for result in entry.results if result.rate == rate)
        curves.append(curve.assign(记录=label))
        settings.append({
            "记录": label, "参数集": plan.cell, "热模型": THERMAL[plan.thermal],
            "温度 / °C": plan.temperature_c, "初始状态": "参数集" if plan.initial_from_parameters else f"{plan.initial_soc_pct:g}% SOC",
            "截止 / V": plan.cutoff_v, "最长 / min": plan.duration_min, "电流 / A": curve.current_a.iloc[0],
            "容量 / Ah": round(curve.capacity_ah.iloc[-1], 5),
            "层厚改动 / μm": "、".join(f"{name} {v:g}" for name, v in plan.geometry_um) or "默认",
        })
    st.dataframe(settings, hide_index=True)
    curves_chart(pd.concat(curves, ignore_index=True), "voltage_v", "端电压 / V", "记录")
    matching = [item for item in entries if item.rate == rate]
    if not matching:
        st.caption("请先在当前版本的实测验证中保存该倍率的实验曲线，再比较各版本误差。")
        return
    labels = {item.entry_id: f"#{item.entry_id} · {item.source}" for item in matching}
    number = st.selectbox("共同实测基准", list(labels), format_func=labels.get)
    item = next(item for item in matching if item.entry_id == number)
    try:
        scores = research.benchmark(runs, item)
    except ValueError as error:
        st.warning(str(error))
        return
    st.dataframe(scores, hide_index=True, column_config={
        "RMSE / mV": st.column_config.NumberColumn(format="%.2f"),
        "MAE / mV": st.column_config.NumberColumn(format="%.2f"),
        "建模与求解 / s": st.column_config.NumberColumn(format="%.3f"),
    })
    used = int(scores["共同点数"].iloc[0])
    if used < len(item.measured):
        st.warning(f"共同覆盖 {used} / {len(item.measured)} 个实测点。只报告重叠区间的误差，不作全程排名。")
    else:
        minimum = scores["RMSE / mV"].min()
        names = "、".join(scores.loc[scores["RMSE / mV"].round(2) == round(float(minimum), 2), "记录"])
        st.write(f"在全部 {used} 个实测点上，{names} 的 RMSE 最小，为 {minimum:.2f} mV。")
    st.caption("请核对初始状态、几何、热边界和截止条件。筛选版本后，另用独立实验检验泛化误差。")
    st.download_button("下载同基准对比 CSV", scores.to_csv(index=False).encode("utf-8-sig"),
                       "benchmark.csv", "text/csv", on_click="ignore")
    return scores.to_dict("records")


def assistant_context(run, entries, scores=None) -> dict:
    """Limit remote input to parameters and metrics, excluding raw data and notes."""
    plan = asdict(run.plan)
    if plan["cell"].startswith("BPX-"):
        plan["cell"] = "本地 BPX 参数集"
    summary = archive.summary(run)
    time_ranges = {
        result.rate: [float(result.data.time_s.iloc[0]), float(result.data.time_s.iloc[-1])]
        for result in run.results if not result.data.empty
    }
    for row in summary:
        if row["终止原因"] not in {"达到截止电压", "达到最长时长"}:
            row["终止原因"] = "其他求解事件"
    return {
        "工况": plan, "PyBaMM 版本": run.version, "仿真摘要": summary,
        "求解失败倍率": [item["rate"] for item in run.failures],
        "实测误差摘要": [
            {
                "倍率 / C": item.rate, "用途": item.purpose, "已归档": item.entry_id is not None,
                "RMSE / mV": item.metrics["rmse_mv"], "MAE / mV": item.metrics["mae_mv"],
                "平均偏差（仿真减实测）/ mV": item.metrics["bias_mv"],
                "最大绝对误差 / mV": item.metrics["max_abs_mv"],
                "参与计算的实测点数": item.metrics["used"], "实测总点数": item.metrics["total"],
                "重叠时间区间 / s": [item.metrics["start_s"], item.metrics["end_s"]],
                "仿真时间区间 / s": time_ranges.get(item.rate),
                "RMSE 验收阈值 / mV": item.threshold or None,
                "采样点覆盖": "全部提供的实测点" if item.metrics["used"] == item.metrics["total"] else "部分实测点",
            }
            for item in entries[:8]
        ],
        "共同实测基准对比": scores or [],
    }


def display(run, records, load_into_workspace, review_results):
    st.subheader(f"记录 #{run.record_id} · {run.plan.model}")
    st.text(run.title)
    if run.objective:
        st.text(run.objective)
    lineage = f" · 来自 #{run.parent_id}" if run.parent_id else ""
    st.caption(f"{run.plan.model} · {run.plan.cell} · {THERMAL[run.plan.thermal]} · PyBaMM {run.version} · {run.created_at}{lineage}")
    for failure in run.failures:
        st.error(f"{failure['rate']:g}C 求解失败。")
        st.text(failure["error"])
    with st.container(horizontal=True):
        st.button("载入为新版本", icon=":material/replay:", on_click=load_into_workspace, args=(run,),
                  disabled=run.plan.cell not in cell_catalog())
        if run.results:
            st.download_button("仿真 CSV", run.csv, f"run-{run.record_id}.csv", "text/csv", on_click="ignore")
    with st.expander("导出配置与完整研究包"):
        st.caption("配置包含需求、备注、参数和引用片段。研究包还可能含实测数据、BPX 与可执行脚本。分享前核对授权，仅运行可信脚本。")
        st.download_button("模型配置 JSON", run.json, f"run-{run.record_id}.json", "application/json", on_click="ignore")
        if run.plan.cell in cell_catalog() or any(result.model_info for result in run.results):
            st.download_button("下载完整研究包", lambda: archive.bundle(run, research.assessments(run.record_id)),
                               f"research-{run.record_id}.zip", "application/zip",
                               icon=":material/download:", on_click="ignore")
        else:
            st.caption("缺少这条旧记录的原始 BPX，恢复参数库后可导出完整研究包。")
    if not run.results:
        inspect_model(run)
        review_results("仿真数据", run, [])
        return
    names = ["仿真数据", "模型详情", "实测验证", "版本对比", "研究报告"]
    tab_key = f"view_{run.record_id}"
    if "saved_result" in st.session_state:
        key, number = st.session_state.pop("saved_result")
        st.session_state[f"method_{key}"] = "已存验证"
        st.session_state[f"assessment_{key}"] = number
        st.session_state[tab_key] = "实测验证"
        st.toast(f"已保存验证 #{number}")
    panels = st.tabs(names, key=tab_key, on_change="rerun")
    for name, panel in zip(names, panels):
        if not panel.open:
            continue
        with panel:
            entries, scores = [], None
            if name in {"实测验证", "版本对比", "研究报告"}:
                entries = research.assessments(run.record_id)
            if name == "模型详情":
                inspect_model(run)
            elif name == "实测验证":
                selected = validation(run, entries)
                entries = [selected] if selected else []
            elif name == "版本对比":
                scores = compare_runs(run, entries, records)
            elif name == "研究报告":
                report = archive.report(run, entries)
                st.download_button("下载研究报告", report, f"report-{run.record_id}.md", "text/markdown",
                                   on_click="ignore")
                for block in report.split("\n\n"):
                    if block.startswith("### "):
                        st.markdown("**" + block[4:] + "**")
                    elif block.startswith("## "):
                        st.subheader(block[3:])
                    elif not block.startswith("# "):
                        st.text(block)
            else:
                show_data(run)
            review_results(name, run, entries, scores)
