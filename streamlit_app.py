from dataclasses import asdict, replace
from math import isfinite
from sqlite3 import Error as DatabaseError
from urllib.parse import urlsplit

from workbench_start import disable_pillow_image_math

# Also guard direct "streamlit run" and AppTest entry points.
disable_pillow_image_math()

import streamlit as st
import results_ui

import ai_ui
import knowledge
import research
from battery import (
    BPX_EXAMPLE, BUILT_IN_CELLS, EXAMPLE, GEOMETRY, MODEL_GUIDE, MODEL_PHYSICS, MODELS, THERMAL, Plan,
    cell_catalog, cell_values, geometry_defaults, import_bpx, normalize, parse_request, pybamm,
    recommended_model, solve, validate,
)


st.set_page_config(page_title="锂电池仿真工作台", page_icon=":material/battery_charging_full:", layout="wide")
st.title(":material/battery_charging_full: 锂电池仿真工作台")
st.caption("PyBaMM  ·  单电芯恒流放电  /  本机存储  /  仿真、验证与复现")


def fill_plan(plan: Plan) -> None:
    for key, value in asdict(plan).items():
        if key not in {"rates", "geometry_um"}:
            st.session_state[key] = value
    st.session_state.rate_input = ", ".join(str(rate) for rate in plan.rates)
    st.session_state.geometry_enabled = bool(plan.geometry_um)
    thicknesses = geometry_defaults(plan.cell) | dict(plan.geometry_um)
    for name, thickness in thicknesses.items():
        st.session_state[f"geometry_{name}"] = thickness


def reset_cell_fields() -> None:
    sample = cell_values(st.session_state.cell)
    st.session_state.cutoff_v = sample.lower_voltage
    st.session_state.temperature_c = sample.temperature_c
    for name, thickness in geometry_defaults(st.session_state.cell).items():
        st.session_state[f"geometry_{name}"] = thickness


def apply_request() -> None:
    query = st.session_state.request
    try:
        plan, assumed = parse_request(query)
    except ValueError as error:
        st.session_state.parse_error = str(error)
        return
    if any(not isfinite(value) for value in (
        *plan.rates, plan.temperature_c, plan.initial_soc_pct, plan.cutoff_v, plan.duration_min,
        *(value for _, value in plan.geometry_um),
    )):
        st.session_state.parse_error = "任务参数必须是有限的数字。"
        return
    st.session_state.pop("ai_draft", None)
    fill_request_plan(plan, assumed)


def fill_request_plan(plan: Plan, assumed=(), provider=None) -> None:
    query = st.session_state.request
    st.session_state.parse_error = ""
    st.session_state.plan_provider = provider
    previous = st.session_state.get("applied_request")
    st.session_state.applied_request = query
    st.session_state.assumed = assumed
    if previous != query and query != EXAMPLE and st.session_state.get("title_input") == "LG M50 多倍率放电":
        st.session_state.title_input = f"{plan.cell} · {plan.model} 放电研究"
    fill_plan(plan)


def apply_model(model: str) -> None:
    st.session_state.model = model
    st.session_state.navigation = "仿真工作台"
    st.toast(f"已载入 {model}。")


def apply_cell(cell: str) -> None:
    st.session_state.cell = cell
    st.session_state.geometry_enabled = False
    reset_cell_fields()
    st.session_state.navigation = "仿真工作台"
    st.toast(f"已载入 {cell}。可在仿真工作台确认。")


def load_into_workspace(run: research.ResearchRun) -> None:
    st.session_state.title_input = run.title
    st.session_state.request = run.request
    st.session_state.applied_request = run.request
    st.session_state.parse_error = ""
    st.session_state.assumed = []
    st.session_state.plan_provider = None
    st.session_state.pop("ai_draft", None)
    fill_plan(run.plan)
    st.session_state.parent_id = run.record_id
    st.session_state.objective = run.objective
    st.session_state.navigation = "仿真工作台"
    st.session_state.run_all = False
    st.toast(f"已载入 #{run.record_id}，修改后将另存为新版本。")


def label_cell(key: str) -> str:
    return f"{key} · {cells[key].label}"


def show_source(label: str, source: str) -> None:
    try:
        parsed = urlsplit(source)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            if not parsed.username and not parsed.password and parsed.hostname:
                st.link_button(label, source)
            else:
                st.text(label + " · 来源地址含用户信息或缺少域名")
            return
    except ValueError:
        pass
    st.text(f"{label} · {source}")


def show_reference(ref: knowledge.Reference) -> None:
    st.text(ref.title + (f" · 第 {ref.page} 页" if ref.page is not None else ""))
    st.text(ref.text)
    if ref.source:
        show_source("查看来源", ref.source)


def ecker_plan() -> None:
    st.session_state.request = "用 Ecker2015 的 DFN，25℃，使用参数集初始状态，做 1C 和 5C 恒流放电，截止 2.5V，最多 70 分钟。"
    st.session_state.title_input = "Ecker 公开数据对照"
    st.session_state.run_all = False
    st.session_state.parent_id = None
    st.session_state.navigation = "仿真工作台"
    st.session_state.objective = "在相同初始浓度下对比 1C 和 5C 的端电压误差与建模求解用时。"
    apply_request()
    st.toast("已载入 Ecker 对照工况。可在仿真工作台运行。")


def new_study() -> None:
    state.request = EXAMPLE
    state.objective = ""
    state.title_input = "LG M50 多倍率放电"
    state.parent_id = None
    state.run_all = False
    apply_request()


def load_ai_draft(draft, provider, query, run=None) -> None:
    if draft.plan is None or (run is None and state.request != query):
        return
    rule = knowledge.load_rules().get(draft.plan.cell)
    errors, _ = knowledge.check_plan(draft.plan, rule)
    if errors:
        return
    if run is not None:
        load_into_workspace(run)
        state.request = query
        state.title_input = f"{run.title[:85]} · AI 变体"
        state.objective = query[:500]
    fill_request_plan(draft.plan, draft.assumed, provider)
    state.pop("ai_draft", None)
    st.toast("草案已载入工况表。核对后点击「运行并保存」。")


def begin_research_from_hint(hint) -> None:
    new_study()
    state.request = hint
    state.navigation = "仿真工作台"


def plan_revision_from_hint(record_id, hint) -> None:
    state[f"view_{record_id}"] = "版本对比"
    state[f"revision_{record_id}_query"] = hint


def review_results(task, run, entries, scores=None) -> None:
    context = results_ui.assistant_context(run, entries, scores)
    hint = f"{run.plan.model} {run.plan.cell} {'实测误差' if entries else '放电工况'}"
    scope = f"review_{task}_{run.record_id}"
    next_action = None
    if run.results and run.plan.cell in BUILT_IN_CELLS:
        next_action = lambda hint: plan_revision_from_hint(run.record_id, hint)
    ai_ui.review_panel(ai_settings, task, context, scope=scope, hint=hint, record=True, next_action=next_action)
    if task == "版本对比" and run.plan.cell in BUILT_IN_CELLS:
        ai_ui.plan_panel(ai_settings, "", load_ai_draft, scope=f"revision_{run.record_id}", run=run, context=context)


def workspace() -> None:
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader("1　描述实验")
            st.button("新建研究", icon=":material/add:", on_click=new_study,
                      help="恢复默认示例，清空未保存的改动。已归档的记录会保留。")
        st.text_area(
            "仿真需求", key="request", height=86, max_chars=2000,
            help="可填写电芯、模型、放电倍率、SOC、截止电压、时长，也可指定集总热模型和层厚。",
        )
        with st.container(horizontal=True):
            st.button("生成仿真方案", on_click=apply_request, icon=":material/tune:",
                      help="在本机按规则解析，无需 API Key。")
            st.button("使用公开验证案例", on_click=ecker_plan, icon=":material/science:")
        if st.session_state.parse_error:
            st.error(st.session_state.parse_error)
        if st.session_state.request != st.session_state.applied_request:
            st.caption("需求已修改。生成方案后即可执行当前请求。")
        elif st.session_state.assumed:
            st.caption(f"使用默认值的字段：{'、'.join(st.session_state.assumed)}。可在下方修改。")
        if state.get("plan_provider") and state.request == state.applied_request:
            st.caption(f"已载入 {state.plan_provider} 草案。请核对下方的仿真参数。")
        if workspace_tab.open:
            ai_ui.plan_panel(ai_settings, state.request, load_ai_draft)

    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(border=True):
        st.subheader("2　确认工况")
        title = st.text_input("本次运行名称", key="title_input", max_chars=100)
        objective = st.text_input("研究目标或改动说明", key="objective", max_chars=500,
                                  placeholder="例如，比较不同模型在高倍率下的电压误差和耗时")
        if state.get("parent_id"):
            st.caption(f"基于记录 #{state.parent_id} 创建新版本。")
            if st.button("解除版本关联"):
                state.parent_id = None
                st.rerun()
        st.selectbox("电芯参数集", cells, format_func=label_cell, key="cell", on_change=reset_cell_fields)
        sample = cell_values(st.session_state.cell)
        st.caption(f"标称容量 {sample.capacity:g} Ah · 电压范围 {sample.lower_voltage:g}–{sample.upper_voltage:g} V。切换参数集时会载入其温度、截止电压和层厚默认值。")
        models, thermal = st.columns(2)
        models.selectbox("模型", MODELS, key="model")
        thermal.selectbox("热模型", THERMAL, format_func=THERMAL.get, key="thermal")
        run_all = st.checkbox("同时运行 SPM、SPMe 和 DFN", key="run_all",
                              help="相同电芯和工况下分别求解，自动关联三条记录，先展示上方选定的模型。")
        rate_input = st.text_input("放电倍率 / C", key="rate_input", max_chars=220, help="填数值，多个倍率用逗号分隔，例如 0.5, 1, 2。")
        try:
            rates = tuple(dict.fromkeys(float(field.strip()) for field in normalize(rate_input).replace("、", ",").split(",") if field.strip()))
        except ValueError:
            rates = ()
        st.checkbox("采用参数集初始状态", key="initial_from_parameters", help="用参数集的初始浓度或 BPX 初始状态。关闭后按设定的 SOC 初始化。")
        a, b = st.columns(2)
        a.number_input("初始 SOC / %", step=1.0, key="initial_soc_pct", disabled=st.session_state.initial_from_parameters)
        b.number_input("环境及初始温度 / °C", step=1.0, format="%.2f", key="temperature_c")
        c, d = st.columns(2)
        c.number_input("截止电压 / V", step=0.05, format="%.4f", key="cutoff_v")
        d.number_input("最长时长 / min", step=1.0, format="%.4f", key="duration_min")

        geometry = []
        with st.expander("电芯几何参数"):
            st.checkbox("自定义层厚", key="geometry_enabled")
            defaults = geometry_defaults(st.session_state.cell)
            for label in GEOMETRY:
                thickness = st.number_input(
                    f"{label} / μm", step=1.0, format="%.4f", key=f"geometry_{label}",
                    disabled=not st.session_state.geometry_enabled,
                )
                if st.session_state.geometry_enabled and thickness != defaults[label]:
                    geometry.append((label, thickness))

        plan = Plan(
            st.session_state.model, st.session_state.cell, rates, st.session_state.temperature_c,
            st.session_state.initial_soc_pct, st.session_state.cutoff_v, st.session_state.duration_min,
            st.session_state.thermal, tuple(geometry), st.session_state.initial_from_parameters,
        )
        rule = knowledge.load_rules().get(plan.cell)
        errors, notes = knowledge.check_plan(plan, rule)
        if not title.strip():
            errors.append("请给这次运行填写名称。")

    with right, st.container(border=True):
        st.subheader("3　检查并运行")
        model_count = len(MODELS) if run_all else 1
        a, b = st.columns(2)
        a.metric("模型数量", model_count)
        b.metric("待求解工况", model_count * len(rates))
        if run_all:
            st.caption("同一配置分别求解 SPM、SPMe 和 DFN，结果将自动分组。")
        description, usage = MODELS[plan.model]
        st.markdown(f"**{plan.model} · {description}**")
        st.write(usage)
        if rates and all(isfinite(rate) and rate > 0 for rate in rates):
            recommended = recommended_model(rates)
            st.caption(f"按最高倍率的初选模型为 {recommended}。选型须结合目标量和实验数据。")
            st.text("放电电流：" + "、".join(f"{rate:g}C → {sample.capacity * rate:g} A" for rate in rates))
        if rule:
            st.text(f"实验室规则：≤ {rule.max_rate:g}C · {rule.source}")
        pending = state.request != state.applied_request or bool(state.parse_error)
        if pending:
            st.info("请先根据当前需求生成方案。")
        elif not errors:
            st.success("配置通过运行前检查", icon=":material/check_circle:")
        for message in errors:
            st.error(message)
        for note in notes:
            st.text(note)
        scope = f"{plan.cell} {plan.model} {THERMAL[plan.thermal]} {objective} {st.session_state.applied_request}"
        run_now = st.button(
            "运行并保存", type="primary", icon=":material/play_arrow:",
            disabled=bool(errors or pending), width="stretch",
        )
        st.caption("每次运行都会新建本地记录。完成后可检查模型并验证误差。")
        evidence = knowledge.search(scope, limit=4) if workspace_tab.open or run_now else []
        with st.expander("本次参考资料"):
            show_source("参数集原始来源", cells[plan.cell].source)
            st.markdown(f"[模型选择指南]({MODEL_PHYSICS})")
            for ref in evidence:
                show_reference(ref)

    if run_now and not errors:
        candidates = [plan.model]
        if run_all:
            candidates.extend(name for name in MODELS if name != plan.model)
        runs = []
        progress = st.progress(0, text="正在准备模型")
        for index, model in enumerate(candidates):
            variant = replace(plan, model=model)
            _, checks = validate(variant)
            if rule:
                checks.append(f"实验室倍率上限 {rule.max_rate:g}C · {rule.source}")
            if state.get("plan_provider"):
                checks.append(f"初始工况来自 {state.plan_provider} 草案，由研究者在工作台确认。")
            results, failures = [], []
            for position, rate in enumerate(rates):
                fraction = (index * len(rates) + position) / (len(rates) * len(candidates))
                progress.progress(fraction, text=f"正在求解 {model} · {rate:g}C")
                try:
                    results.append(solve(variant, rate))
                except (pybamm.SolverError, pybamm.ModelError, ValueError, KeyError, RuntimeError, ArithmeticError, TypeError, IndexError, NotImplementedError) as error:
                    failures.append({"rate": rate, "error": str(error)})
            sources = [asdict(knowledge.Reference(plan.cell, cells[plan.cell].label, cells[plan.cell].source))]
            refs = evidence if model == plan.model else knowledge.search(f"{model} {plan.cell} {objective}", limit=4)
            run = research.ResearchRun.record(
                title.strip(), state.applied_request, variant, results, failures,
                sources + [asdict(ref) for ref in refs], checks,
            )
            run.parent_id = state.get("parent_id")
            run.objective = objective.strip()
            runs.append(run)
        progress.progress(1.0, text="正在归档")
        try:
            ids = research.save_batch(runs)
            state.open_record = ids[0]
            st.rerun()
        except (OSError, DatabaseError):
            st.warning("记录保存失败，请检查磁盘和数据目录权限，先下载本次数据和配置。")
            for run in runs:
                st.download_button(f"{run.plan.model} 数据", run.csv(), f"{run.plan.model}.csv", on_click="ignore")
                st.download_button(f"{run.plan.model} 配置", run.json(), f"{run.plan.model}.json", on_click="ignore")



def model_library() -> None:
    st.subheader("可复用的模型和电芯参数")
    with st.expander("导入 BPX 参数集"):
        st.caption("仅导入来源可信且有权使用的 BPX JSON（≤ 2 MB）。导入后可用于等温放电，参数会保存在本机。")
        st.markdown(f"[PyBaMM BPX 格式与示例]({BPX_EXAMPLE})")
        with st.form("import_bpx", border=False):
            uploaded = st.file_uploader("BPX 参数文件", type=["json"], max_upload_size=2)
            label = st.text_input("电芯名称", max_chars=80, placeholder="例如 课题组自测 NMC 电芯")
            source = st.text_input("参数来源", max_chars=300, placeholder="论文链接、仓库或实验记录编号")
            if st.form_submit_button("校验并加入参数库"):
                try:
                    if not uploaded:
                        raise ValueError("请先上传一份 BPX JSON。")
                    key = import_bpx(uploaded.getvalue(), label, source)
                    st.toast(f"参数集已加入模型库 · {key}")
                    st.rerun()
                except (OSError, DatabaseError, ValueError) as error:
                    st.text(str(error))

    with st.expander("公开模型与科研工具"):
        st.button("载入 Ecker 公开数据对照工况", on_click=ecker_plan)
        st.markdown(f"[PyBaMM 对照案例]({knowledge.VALIDATION_GUIDE})")
        for ref in knowledge.PUBLIC_PROJECTS:
            show_reference(ref)
    query = normalize(st.text_input("查找模型、材料体系或参数集", placeholder="例如 DFN、LG M50、磷酸铁锂"))
    st.markdown(f"[PyBaMM 官方模型与案例]({MODEL_GUIDE}) · [选型说明]({MODEL_PHYSICS})")
    model_choices = [name for name, description in MODELS.items() if query.strip() in normalize(" ".join((name, *description)))]
    cell_choices = [name for name, cell in cells.items() if query.strip() in normalize(" ".join((name, cell.label, *cell.aliases)))]
    ai_ui.review_panel(
        ai_settings, "模型选型",
        {"模型库": MODELS, "内置电芯": {name: cell.label for name, cell in BUILT_IN_CELLS.items()}},
        scope="catalog", hint=query or "SPM SPMe DFN 选型",
        next_action=begin_research_from_hint, action_label="将建议带到仿真工作台",
    )
    if not model_choices and not cell_choices:
        st.info("没有匹配项。可尝试模型缩写或电芯参数集名称。")
        return
    for name in model_choices:
        with st.container(border=True):
            label, description = MODELS[name]
            st.markdown(f"**{name} · {label}**")
            st.write(description)
            st.button("在工作台使用", key=f"use_{name}", on_click=apply_model, args=(name,))
    for name in cell_choices:
        with st.container(border=True):
            st.text(label_cell(name))
            sample = cell_values(name)
            st.caption(f"PyBaMM 参数集标称容量 {sample.capacity:g} Ah · {sample.lower_voltage:g}–{sample.upper_voltage:g} V")
            show_source("参数来源", cells[name].source)
            st.button("载入电芯参数", key=f"use_{name}", on_click=apply_cell, args=(name,))


def knowledge_library() -> None:
    references, rules = st.columns([3, 2], gap="medium")
    with references:
        st.subheader("论文与研究资料")
        query = st.text_input("检索资料", placeholder="例如 截止电压、温度、SPMe")
        with st.expander("导入论文或实验笔记"):
            st.caption("仅导入有权使用的可信文件。资料片段及文件名可能随研究记录导出。")
            item = st.file_uploader("文件", type=["pdf", "md", "txt"], max_upload_size=knowledge.UPLOAD_MB, key="knowledge_file")
            if st.button("加入知识库", disabled=item is None):
                try:
                    count = knowledge.ingest(item.name, item.getvalue())
                    st.success(f"已索引 {count} 条资料片段。" if count else "这份文件已在知识库中。")
                except (OSError, DatabaseError, ValueError) as error:
                    st.text(str(error))
        ai_ui.review_panel(ai_settings, "知识与规则", {"适用范围": "锂离子单电芯恒流放电"},
                           scope="knowledge", hint=query or "截止电压 倍率 温度",
                           next_action=begin_research_from_hint, action_label="将建议带到仿真工作台")
        hits = knowledge.search(query, 10)
        if not hits:
            st.caption("没有找到相关资料。")
        for entry in hits:
            with st.container(border=True):
                show_reference(entry)
    with rules, st.container(border=True):
        st.subheader("实验室规则")
        st.caption("可为每个参数集保存一条有来源的倍率上限。超过上限时，工作台会阻止运行。")
        with st.form("lab_rules", border=False):
            cell = st.selectbox("适用电芯参数集", cells, format_func=label_cell)
            limit = st.number_input("倍率上限 / C", value=2.0, min_value=0.0001, step=0.1)
            source = st.text_input("依据", placeholder="论文、实验报告或实验室规程", max_chars=200)
            if st.form_submit_button("保存规则"):
                try:
                    knowledge.save_rule(knowledge.RateRule(cell, limit, source))
                    st.toast("规则已保存")
                    st.rerun()
                except (OSError, DatabaseError, ValueError) as error:
                    st.text(str(error))
        for rule in knowledge.load_rules().values():
            st.text(f"{rule.cell}  ≤ {rule.max_rate:g}C · {rule.source}")
            if st.button("停用此规则", key=f"remove_{rule.cell}"):
                knowledge.delete_rule(rule.cell)
                st.rerun()


def history() -> None:
    records = research.list_runs()
    if not records:
        st.info("请先在仿真工作台运行一个方案。完成后即可检查模型、查看数据和验证误差。")
        return
    counts = research.validation_counts()
    needle = normalize(st.text_input("查找历史运行", placeholder="按名称、模型或参数集筛选", key="search_runs"))
    options = {
        number: f"#{number} · {title} · {setting} · {counts.get(number, 0)} 个倍率有验证 · {created[:16].replace('T', ' ')}"
        for number, title, created, setting in records
        if needle.strip() in normalize(f"#{number} {title} {setting}")
    }
    if not options:
        st.caption("没有匹配的记录。")
        return
    if state.get("selected_run") not in options:
        state.selected_run = state.last_record if state.get("last_record") in options else next(iter(options))
    selected = st.selectbox("研究记录", list(options), format_func=options.get, key="selected_run")
    state.last_record = selected
    results_ui.display(research.load(selected), records, load_into_workspace, review_results)


state = st.session_state
ai_settings = ai_ui.settings()
cells = cell_catalog()
if "applied_request" not in state:
    new_study()
if "open_record" in state:
    state.selected_run = state.pop("open_record")
    state.search_runs = ""
    state.navigation = "研究记录与验证"
workspace_tab, history_tab, models_tab, knowledge_tab = st.tabs(
    ["仿真工作台", "研究记录与验证", "模型库", "知识库"], key="navigation", on_change="rerun",
)
with workspace_tab:
    workspace()
if history_tab.open:
    with history_tab:
        history()
if models_tab.open:
    with models_tab:
        model_library()
if knowledge_tab.open:
    with knowledge_tab:
        knowledge_library()
