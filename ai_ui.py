"""Streamlit controls shared across the optional research assistant."""

from dataclasses import dataclass, field

import streamlit as st

import ai_planner
import knowledge
from battery import THERMAL, Plan


BAILIAN = "阿里云百炼"
PLUS_TASKS = frozenset({"实测验证", "版本对比", "研究报告", "下一版工况"})


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str | None
    key: str = field(repr=False)
    share_references: bool = False
    base_url: str = ""

    def request_context(self, query, hint):
        return knowledge.search(f"{query} {hint}", limit=4, include_uploaded=self.share_references)

    def model_for(self, task: str) -> str:
        if self.model is not None:
            return self.model
        if self.provider == BAILIAN and task in PLUS_TASKS:
            return "qwen3.7-plus"
        return ai_planner.PROVIDERS[self.provider].model

    def signature(self, resolved_model: str):
        return self.provider, resolved_model, self.share_references, self.base_url


def settings() -> Settings:
    with st.sidebar.expander("大模型 API（可选）"):
        provider = st.selectbox("API 服务商", tuple(ai_planner.PROVIDERS), key="ai_provider")
        model = None
        manual = True
        if provider == BAILIAN:
            mode = st.segmented_control("模型选择", ["自动", "手动"], default="自动", key="ai_bailian_mode")
            manual = mode == "手动"
            if not manual:
                st.caption("工况草案和基础解读用 Flash。实测误差、版本对比、下一版工况和研究报告用 Plus。")
        if manual:
            model = st.text_input("API 模型名称", value=ai_planner.PROVIDERS[provider].model,
                                  max_chars=120, key=f"ai_model_{provider}").strip()
        key = st.text_input("API Key", type="password", max_chars=512, key=f"ai_key_{provider}",
                            help="仅用于当前会话中的 API 请求。")
        base_url = ""
        if provider == BAILIAN:
            base_url = st.text_input("百炼 Base URL（专属业务空间）", key="ai_bailian_url", max_chars=250,
                                     help="可填现有项目的专属地址。留空使用北京地域通用地址。")
        share = st.checkbox("允许发送匹配的本地文献或笔记片段", key="ai_share_references")
        st.caption("填写后可在各页面主动发起 AI 请求，可能产生服务费用。")
    return Settings(provider, model, key, share, base_url.strip())


def privacy_note(config: Settings, context: str) -> None:
    references = "可包括本地资料片段" if config.share_references else "仅使用内置资料"
    st.caption(f"点击请求时发送{context}及最多 4 条参考片段（{references}）。"
               "原始文件、实测曲线和密钥不会进入请求正文。")
    if not config.key.strip():
        st.caption("在侧栏填写 API Key 后可启用。现有本地功能始终可用。")


def show_references(refs) -> None:
    if refs:
        st.caption("随请求提供的参考资料")
        for ref in refs:
            st.text(ref.title + (f" · 第 {ref.page} 页" if ref.page is not None else ""))


def show_plan(plan: Plan, assumed) -> None:
    st.text(f"{plan.cell} · {plan.model} · {THERMAL[plan.thermal]} · {plan.temperature_c:g} °C")
    rates = "、".join(f"{rate:g}C" for rate in plan.rates)
    initial = "参数集初始状态" if plan.initial_from_parameters else f"SOC {plan.initial_soc_pct:g}%"
    st.text(f"{rates} · {initial} · 截止 {plan.cutoff_v:g} V · 最长 {plan.duration_min:g} 分钟")
    if plan.geometry_um:
        st.text("、".join(f"{label} {value:g} μm" for label, value in plan.geometry_um))
    if assumed:
        st.caption("本机补充的字段包括 " + "、".join(assumed) + "。版本优化优先沿用上一版。")


def plan_panel(config, query, load, *, scope="ai", run=None, context=None) -> None:
    state = st.session_state
    revision = run is not None
    label = "AI 提出下一版工况" if revision else "使用大模型理解需求（可选）"
    with st.expander(label):
        if revision:
            query = st.text_area("下一轮实验目标", max_chars=1000, key=f"{scope}_query",
                                 placeholder="例如保持电芯、温度和电流一致，改用 SPMe 对照耗时。")
        privacy_note(config, "实验目标和当前版本摘要" if revision else "仿真需求和内置模型目录")
        model = config.model_for("下一版工况" if revision else "工况草案")
        if config.model is None:
            st.caption(f"本次请求会使用 {model}。")
        origin = query, config.signature(model), context, run.record_id if revision else None
        if st.button("请求下一版工况" if revision else "请求大模型草案", key=f"{scope}_generate",
                     disabled=not config.key.strip() or not query.strip(), icon=":material/auto_awesome:"):
            state.pop("ai_draft", None)
            hint = f"{run.plan.model} {run.plan.cell}" if revision else ""
            refs = config.request_context(query, hint)
            try:
                with st.spinner("正在请求大模型草案…"):
                    draft = ai_planner.request_draft(
                        config.provider, model, config.key, query, refs,
                        baseline=run.plan if revision else None, results_context=context,
                        base_url=config.base_url,
                    )
                state.ai_draft = (origin, draft, refs)
            except ai_planner.PlannerError as error:
                st.error(str(error))

        saved = state.get("ai_draft")
        if not saved or saved[0] != origin:
            return
        _, draft, refs = saved
        st.text(draft.message)
        show_references(refs)
        if draft.plan is None:
            st.info("请补充工况后重新请求。" if draft.status == "clarify" else "当前求解器无法运行这类工况。")
            return

        plan = draft.plan
        rule = knowledge.load_rules().get(plan.cell)
        errors, notes = knowledge.check_plan(plan, rule)
        show_plan(plan, draft.assumed)
        if rule:
            st.text(f"本机实验室倍率上限 {rule.max_rate:g}C · {rule.source}")
        if errors:
            for error in errors:
                st.error(error)
        else:
            st.success("草案通过本机工况检查")
        for note in notes:
            st.text(note)
        st.button("载入为试验新版本" if revision else "载入草案到工况表", key=f"{scope}_load",
                  on_click=load, args=(draft, config.provider, query, run), disabled=bool(errors))


def review_panel(config, task, context, *, scope, hint="", record=False,
                 next_action=None, action_label="用建议规划下一版") -> None:
    state = st.session_state
    labels = {"知识与规则": "AI 归纳证据与规则", "模型选型": "AI 辅助选型",
              "研究报告": "AI 起草研究小结"}
    with st.expander(labels.get(task, f"AI 解读{task}")):
        question = st.text_input("想了解的问题（可选）", key=f"{scope}_question", max_chars=500)
        privacy_note(config, "问题和当前记录的参数及汇总指标" if record else "问题和内置资料")
        model = config.model_for(task)
        if config.model is None:
            st.caption(f"本次请求会使用 {model}。")
        origin = scope, question, config.signature(model), context
        if st.button("请求 AI 分析", key=f"{scope}_review", icon=":material/auto_awesome:",
                     disabled=not config.key.strip()):
            state.pop("ai_review", None)
            refs = config.request_context(question, hint)
            try:
                with st.spinner("正在请求分析…"):
                    review = ai_planner.request_review(
                        config.provider, model, config.key, task, question, context, refs,
                        base_url=config.base_url,
                    )
                state.ai_review = (origin, review, refs)
            except ai_planner.PlannerError as error:
                st.error(str(error))
        saved = state.get("ai_review")
        if not saved or saved[0] != origin:
            return
        _, review, refs = saved
        st.text(review.summary)
        for label, items in (("观察与依据", review.observations), ("下一步验证", review.next_steps)):
            if items:
                st.caption(label)
                for item in items:
                    st.text("• " + item)
        show_references(refs)
        if next_action and review.next_steps:
            st.button(action_label, key=f"{scope}_continue", on_click=next_action, args=(review.next_steps[0],))
        if task == "研究报告":
            text = "\n\n".join(("AI 研究小结（待核对）", review.summary,
                                "\n".join(review.observations), "\n".join(review.next_steps)))
            st.download_button("下载 AI 研究小结", text, f"{scope}-draft.txt", "text/plain",
                               on_click="ignore")

