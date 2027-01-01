"""Local reference library and user-defined discharge rules."""

import re
from heapq import nlargest
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from battery import BUILT_IN_CELLS, MODEL_PHYSICS, Plan, cell_catalog, normalize, validate


LIBRARY = Path(__file__).resolve().parent / "data" / "library.sqlite3"
UPLOAD_MB = 10


@dataclass(frozen=True)
class Reference:
    title: str
    text: str
    source: str = ""
    page: int | None = None


@dataclass(frozen=True)
class RateRule:
    cell: str
    max_rate: float
    source: str


EXPERIMENT_GUIDE = (
    "https://docs.pybamm.org/en/stable/source/examples/notebooks/getting_started/"
    "tutorial-5-run-experiments.html"
)
VALIDATION_GUIDE = (
    "https://docs.pybamm.org/en/stable/source/examples/notebooks/models/compare-ecker-data.html"
)
PUBLIC_PROJECTS = (
    Reference("Battery-Sim-Agent · 参数反演", "用 PyBaMM 求解，将仿真与目标数据的误差反馈给智能体，提出下一轮参数更新。适合研究实测曲线拟合与参数辨识。", "https://arxiv.org/abs/2605.29560"),
    Reference("ABRAgent · 文献证据与物理审查", "从文献提取结构化证据，记录材料体系和测试条件，再独立审查方案与证据是否匹配。", "https://arxiv.org/abs/2612.05305"),
    Reference("Battery Research Twin · 可复现实验配置", "把电芯来源、参数、试验协议和验证结果存成配置与 CSV/JSON，支持替换物理子模型。", "https://github.com/vicena-labs/battery-research-twin"),
    Reference("About:Energy · 公开 BPX 参数及验证", "提供石墨/NMC111 和石墨/LFP 的 DFN 参数及验证算例。可获取 BPX JSON 后导入本工作台。", "https://github.com/About-Energy-OpenSource/About-Energy-BPX-Parameterisation"),
    Reference("PyProBE · 电池实测数据处理", "将不同测试设备的数据整理成可追溯的时间、单位和试验工步，供对照实验复用。", "https://joss.theoj.org/papers/10.21105/joss.07474"),
    Reference("PyBaMM Model Zoo · 社区模型", "收集 PyBaMM 社区和合作方的电池模型。该目录按模型提供来源及安装信息。", "https://pybamm.org/ecosystem/"),
)
BUILT_INS = (
    Reference("倍率与电流", "恒流放电时，正的放电电流（A）等于倍率（C）乘参数集的标称容量（Ah）。用不同电芯参数时，同倍率可对应不同电流。", EXPERIMENT_GUIDE),
    Reference("SPM、SPMe 和 DFN 选型", "SPM 忽略电解液动态。SPMe 加入电解液浓度和电势变化。DFN 可用于较高倍率和降阶模型对照。选型以目标量、工况和实验结果为依据。", MODEL_PHYSICS),
    Reference("截止电压与初始 SOC", "恒流放电可在达到端电压下限或达到指定时长时终止。截止电压应来自对应电芯的参数集或实验协议。低初始 SOC 和较大电流可能让初始端电压已低于截止值。", EXPERIMENT_GUIDE),
    Reference("等温与温度参数", "等温仿真给定恒定温度。若需要预测温升，应使用带热子模型的配置及相应热物性和边界条件。", MODEL_PHYSICS),
    Reference("实验电压对照", "对照仿真和实测电压时应核对电芯、倍率、温度、初始 SOC、截止条件和时间零点。PyBaMM 官方示例用 Ecker 的 1C 和 5C 数据验证 DFN。", VALIDATION_GUIDE),
    *(Reference(f"{name} · {cell.label}", f"{name} 是 {cell.label} 的内置参数集。可用的电芯名称：{'、'.join(cell.aliases)}。", cell.source) for name, cell in BUILT_IN_CELLS.items()),
    *PUBLIC_PROJECTS,
)


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS snippets (
            document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
            filename TEXT NOT NULL, page INTEGER, content TEXT NOT NULL,
            PRIMARY KEY (document_id, ordinal)
        );
        CREATE TABLE IF NOT EXISTS rate_rules (
            cell TEXT PRIMARY KEY, max_rate REAL NOT NULL, source TEXT NOT NULL
        );
    """)
    return db


def ingest(name: str, payload: bytes, path: Path = LIBRARY) -> int:
    if not payload or len(payload) > UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"请选择不超过 {UPLOAD_MB} MB 的非空文件。")
    name = Path(name).name
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        if not payload.startswith(b"%PDF-"):
            raise ValueError("文件头与 PDF 格式不符。")
        try:
            reader = PdfReader(BytesIO(payload))
            if reader.is_encrypted:
                raise ValueError("请上传可直接打开的 PDF。")
            if len(reader.pages) > 150:
                raise ValueError("单份 PDF 最多 150 页。请上传相关章节。")
            pages, length = [], 0
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                length += len(text)
                if length > 2_000_000:
                    raise ValueError("单份 PDF 提取文本超过 200 万字，请按章节导入。")
                pages.append((number, text))
        except (PyPdfError, RecursionError, ArithmeticError, IndexError, KeyError, TypeError) as error:
            raise ValueError("无法读取这份 PDF。") from error
    elif suffix in {".md", ".txt"}:
        try:
            content = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                content = payload.decode("gb18030")
            except UnicodeDecodeError as error:
                raise ValueError("请以 UTF-8 保存文本后重新上传。") from error
        if "\0" in content or len(content) > 2_000_000:
            raise ValueError("请导入 200 万字以内的纯文本。")
        pages = [(None, content)]
    else:
        raise ValueError("请选择 PDF、Markdown 或 TXT 文件。")

    snippets = []
    for number, text in pages:
        compact = " ".join(text.split())
        for start in range(0, len(compact), 480):
            snippets.append((number, compact[start:start + 600]))
    if not snippets:
        raise ValueError("没有可索引的文字。扫描版 PDF 需先做文字识别。")

    document_id = sha256(payload).hexdigest()
    with closing(connect(path)) as db, db:
        if db.execute("SELECT 1 FROM snippets WHERE document_id = ?", (document_id,)).fetchone():
            return 0
        db.executemany(
            "INSERT OR IGNORE INTO snippets VALUES (?, ?, ?, ?, ?)",
            [(document_id, index, name, page, text) for index, (page, text) in enumerate(snippets)],
        )
    return len(snippets)


def terms(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z][a-z0-9]+", normalize(text)))
    for group in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(group) == 1:
            tokens.add(group)
        else:
            tokens.update(group[i:i + 2] for i in range(len(group) - 1))
    return tokens


def search(query: str, limit: int = 6, path: Path = LIBRARY, *,
           include_uploaded: bool = True) -> list[Reference]:
    query_tokens = terms(query)
    def records():
        yield from BUILT_INS
        if include_uploaded and path.is_file():
            with closing(connect(path)) as db:
                yield from (
                    Reference(name, content, page=page)
                    for name, page, content in db.execute(
                        "SELECT filename, page, content FROM snippets ORDER BY filename, ordinal"
                    )
                )
    if not query_tokens:
        return list(BUILT_INS[:limit]) if not query.strip() else []

    needle = normalize(query.strip())
    def relevance(item):
        body = normalize(f"{item.title} {item.text}")
        score = 3 * len(query_tokens & terms(item.title)) + len(query_tokens & terms(body))
        if needle in body:
            score += 6
        return score

    ranked = nlargest(limit, ((relevance(item), item) for item in records()), key=lambda pair: pair[0])
    return [item for score, item in ranked if score]


def save_rule(rule: RateRule, path: Path = LIBRARY) -> None:
    if rule.cell not in cell_catalog() or not isfinite(rule.max_rate) or rule.max_rate <= 0 or not rule.source.strip():
        raise ValueError("请填写大于 0 的倍率上限及其来源。")
    with closing(connect(path)) as db, db:
        db.execute(
            "INSERT INTO rate_rules VALUES (?, ?, ?) ON CONFLICT(cell) DO UPDATE "
            "SET max_rate = excluded.max_rate, source = excluded.source",
            (rule.cell, rule.max_rate, rule.source.strip()),
        )


def load_rules(path: Path = LIBRARY) -> dict[str, RateRule]:
    if not path.is_file():
        return {}
    with closing(connect(path)) as db:
        return {cell: RateRule(cell, rate, source) for cell, rate, source in db.execute("SELECT * FROM rate_rules")}


def check_plan(plan: Plan, rule: RateRule | None) -> tuple[list[str], list[str]]:
    """Apply the same physical and lab checks to drafts and editable plans."""
    errors, notes = validate(plan)
    if rule and any(rate > rule.max_rate for rate in plan.rates):
        errors.append(f"超出 {plan.cell} 的实验室倍率上限 {rule.max_rate:g}C。")
    return errors, notes


def delete_rule(cell: str, path: Path = LIBRARY) -> None:
    with closing(connect(path)) as db, db:
        db.execute("DELETE FROM rate_rules WHERE cell = ?", (cell,))
