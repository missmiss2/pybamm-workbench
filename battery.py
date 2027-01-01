"""Model catalog, discharge planning and PyBaMM execution."""

import json
import os
import re
import sqlite3
import unicodedata
import warnings
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

os.environ["PYBAMM_DISABLE_TELEMETRY"] = "true"
import pybamm


MODEL_GUIDE = "https://docs.pybamm.org/en/stable/source/examples/index.html"
MODEL_PHYSICS = (
    "https://docs.pybamm.org/en/pybamm-v26.12.1.0/"
    "source/user_guide/fundamentals/battery_models.html"
)
MODELS = {
    "SPM": ("单颗粒模型", "用每个电极的代表性颗粒描述固相扩散，适合低倍率基线。"),
    "SPMe": ("含电解液的单颗粒模型", "在 SPM 基础上考虑电解液浓度和电势变化。"),
    "DFN": ("Doyle–Fuller–Newman 模型", "解析电极和电解液的空间分布，可用于较高倍率与降阶模型对照。"),
}
THERMAL = {"isothermal": "等温", "lumped": "集总热模型"}
LUMPED_CELLS = {"Chen2020", "Ecker2015"}
GEOMETRY = {
    "负极厚度": "Negative electrode thickness [m]",
    "隔膜厚度": "Separator thickness [m]",
    "正极厚度": "Positive electrode thickness [m]",
}
BPX_DB = Path(__file__).resolve().parent / "data" / "bpx.sqlite3"
BPX_EXAMPLE = (
    "https://docs.pybamm.org/en/stable/source/examples/notebooks/parameterization/bpx.html"
)


@dataclass(frozen=True)
class Cell:
    label: str
    aliases: tuple[str, ...]
    source: str
    import_notes: tuple[str, ...] = ()


BUILT_IN_CELLS = {
    "Chen2020": Cell(
        "LG M50 · NMC811",
        ("Chen2020", "LG M50", "LGM50", "NMC", "NMC811", "三元锂"),
        "https://doi.org/10.1149/1945-7111/ab9050",
    ),
    "Ecker2015": Cell(
        "Kokam SLPB 75106100 · Ecker 参数",
        ("Ecker2015", "Ecker"),
        "https://doi.org/10.1149/2.0551509jes",
    ),
    "Prada2013": Cell(
        "磷酸铁锂 · LFP",
        ("Prada2013", "Prada", "LFP", "磷酸铁锂"),
        "https://doi.org/10.1149/2.053304jes",
    ),
}


def cell_catalog() -> dict[str, Cell]:
    cells = BUILT_IN_CELLS.copy()
    if BPX_DB.is_file():
        with closing(sqlite3.connect(BPX_DB)) as db:
            for key, label, source, notes in db.execute("SELECT key, label, source, notes FROM bpx_cells ORDER BY label"):
                cells[key] = Cell(label, (key, label), source, tuple(json.loads(notes)))
    return cells


def read_bpx(cell: str) -> str:
    if not BPX_DB.is_file():
        raise ValueError(f"缺少 {cell} 的 BPX 参数库。请恢复原参数文件。")
    with closing(sqlite3.connect(BPX_DB)) as db:
        found = db.execute("SELECT content FROM bpx_cells WHERE key = ?", (cell,)).fetchone()
    if found is None:
        raise ValueError(f"未找到 {cell} 的 BPX 参数。")
    return found[0]


def parameter_values(cell: str) -> pybamm.ParameterValues:
    if cell in BUILT_IN_CELLS:
        return pybamm.ParameterValues(cell)
    return pybamm.ParameterValues.create_from_bpx_obj(json.loads(read_bpx(cell)))


def import_bpx(payload: bytes, label: str, source: str) -> str:
    if not label.strip() or not source.strip():
        raise ValueError("请填写电芯名称和参数来源。")
    if not payload or len(payload) > 2 * 1024 * 1024:
        raise ValueError("请选择不超过 2 MB 的非空 BPX JSON。")
    try:
        original = json.loads(payload)
        if not isinstance(original, dict):
            raise ValueError("BPX 根节点应为 JSON 对象。")
        canonical = json.dumps(original, ensure_ascii=False, sort_keys=True, allow_nan=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            values = pybamm.ParameterValues.create_from_bpx_obj(original)
        base = extract_cell_values(values)
        dimensions = [float(values[key]) for key in GEOMETRY.values()]
        canonical.encode("utf-8")
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, ArithmeticError, RecursionError) as error:
        raise ValueError("无法导入 BPX，请核对 JSON 格式、物理参数和 BPX 版本。") from error
    if any(not isfinite(number) or number <= 0 for number in (base.capacity, *dimensions)):
        raise ValueError("BPX 的容量和层厚必须为有限且大于 0 的值。")
    if not (isfinite(base.lower_voltage) and isfinite(base.upper_voltage) and base.lower_voltage < base.upper_voltage):
        raise ValueError("BPX 截止电压范围无效。")
    if not isfinite(base.temperature_c) or base.temperature_c <= -273.15:
        raise ValueError("BPX 温度参数无效。")
    notes = list(dict.fromkeys(str(item.message) for item in caught))
    key = "BPX-" + sha256(canonical.encode("utf-8")).hexdigest()[:16]
    BPX_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(BPX_DB)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS bpx_cells (key TEXT PRIMARY KEY, label TEXT, source TEXT, content TEXT, notes TEXT)")
        db.execute("INSERT OR IGNORE INTO bpx_cells VALUES (?, ?, ?, ?, ?)", (key, label.strip(), source.strip(), canonical, json.dumps(notes, ensure_ascii=False)))
    return key


@dataclass(frozen=True)
class CellValues:
    capacity: float
    lower_voltage: float
    upper_voltage: float
    temperature_c: float


def extract_cell_values(values: pybamm.ParameterValues) -> CellValues:
    # Some electrochemical-only BPX files omit the ambient temperature.
    ambient = values.get("Ambient temperature [K]", 298.15)
    return CellValues(
        float(values["Nominal cell capacity [A.h]"]),
        float(values["Lower voltage cut-off [V]"]),
        float(values["Upper voltage cut-off [V]"]),
        round(float(ambient) - 273.15, 2),
    )


@lru_cache(maxsize=64)
def cell_values(cell: str) -> CellValues:
    return extract_cell_values(parameter_values(cell))


@dataclass(frozen=True)
class Plan:
    model: str
    cell: str
    rates: tuple[float, ...]
    temperature_c: float
    initial_soc_pct: float
    cutoff_v: float
    duration_min: float
    thermal: str = "isothermal"
    geometry_um: tuple[tuple[str, float], ...] = ()
    initial_from_parameters: bool = False


@lru_cache(maxsize=64)
def geometry_defaults(cell: str) -> dict[str, float]:
    values = parameter_values(cell)
    return {label: round(float(values[key]) * 1e6, 4) for label, key in GEOMETRY.items()}


NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)"
RATE_LIST = re.compile(
    rf"(?<![\w./]){NUMBER}(?:\s*c\b|\s*倍(?:率)?)?"
    rf"(?:\s*(?:[,、，/]|和|与|及)\s*{NUMBER}(?:\s*c\b|\s*倍(?:率)?)?)*"
    r"\s*(?:c(?![a-z])|倍(?:率)?)",
    re.IGNORECASE | re.ASCII,
)
RATE_FRACTION = re.compile(rf"(?<![a-z0-9°])c\s*/\s*({NUMBER})(?![\d.])", re.IGNORECASE)
EXAMPLE = "用 LG M50，25℃，初始 SOC 100%，比较 0.5C、1C 和 2C 恒流放电，截止 2.8V，最多 180 分钟。"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).replace("−", "-").casefold()


def parse_rates(text: str) -> tuple[float, ...]:
    text = normalize(text)
    values = []
    matched = list(RATE_FRACTION.finditer(text))
    for item in matched:
        denominator = float(item[1])
        if denominator <= 0:
            raise ValueError("C/n 的分母必须大于 0。")
        values.append((item.start(), (1 / denominator,)))
    text = RATE_FRACTION.sub(lambda match: " " * len(match[0]), text)
    for item in RATE_LIST.finditer(text):
        values.append((item.start(), tuple(map(float, re.findall(NUMBER, item[0])))))
    return tuple(dict.fromkeys(rate for _, rates in sorted(values) for rate in rates))


def recommended_model(rates: tuple[float, ...]) -> str:
    largest = max(rates)
    if largest >= 2:
        return "DFN"
    if largest > 0.5:
        return "SPMe"
    return "SPM"


def parse_request(request: str) -> tuple[Plan, list[str]]:
    if len(request) > 2000:
        raise ValueError("请将仿真需求缩短至 2000 字以内。")
    text = normalize(request)
    if not re.search(r"放电|discharge", text):
        raise ValueError("请明确写出“放电”，例如“用 LG M50 做 1C 恒流放电”。")
    if re.search(r"充放电|充电|循环|脉冲|变电流|恒压|\bcccv\b|\bcharging\b|\bpulse\b|\bcycles?\b", text):
        raise ValueError("当前工作台支持单电芯恒流放电。请将任务改为单个放电工步。")
    if re.search(r"(?<![a-z0-9])[23]d(?![a-z0-9])|二维|三维|温度场|热失控|析锂|老化|衰减|\bsei\b|\beis\b", text):
        raise ValueError("当前支持等温与集总热放电模型。请使用模型库中的物理选项。")

    models = [name for name in MODELS if re.search(rf"(?<![a-z0-9]){name.casefold()}(?![a-z0-9])", text)]
    catalog = cell_catalog()
    def mentions(alias: str) -> bool:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(normalize(alias))}(?![a-z0-9])", text))

    cells = [name for name in catalog if mentions(name)]
    ids = re.findall(r"(?<![a-z0-9])bpx-[a-z0-9]+", text)
    if any(item not in {name.casefold() for name in catalog} for item in ids):
        raise ValueError("未找到输入中的 BPX 参数集。请先在模型库导入它。")
    if not cells:
        cells = [name for name, cell in catalog.items() if any(mentions(alias) for alias in cell.aliases)]
    if len(models) > 1 or len(cells) > 1:
        raise ValueError("每组任务使用一个模型和一套电芯参数。可在同一组里比较多个倍率。")
    if re.search(r"钠离子|锂硫|钛酸锂|钴酸锂|锂金属|固态电池|半电池|\bnca\b|\blco\b|\bnmc(?!811\b)\s*\d{3}\b", text):
        raise ValueError("请在模型库中选择当前支持的锂离子全电池参数集。")
    if re.search(rf"{NUMBER}\s*(?:ma|a|安培)(?![a-z0-9])", text):
        raise ValueError("请把放电电流换算成倍率再输入，例如 5 A ÷ 5 Ah = 1C。")

    rates = parse_rates(re.sub(r"bpx-[a-z0-9]+", " ", text))
    if not rates:
        raise ValueError("请填写带单位的倍率，例如 0.5C、1C、2C 或 C/2。")

    cell = cells[0] if cells else "Chen2020"
    defaults = cell_values(cell)
    temperatures = re.findall(rf"({NUMBER})\s*(?:°\s*c|摄氏度|度)", text)
    voltages = re.findall(rf"({NUMBER})\s*(?:v(?![a-z])|伏(?:特)?)", text)
    soc = re.findall(rf"(?:初始\s*)?(?:soc|荷电状态)\s*(?:为|=|:)?\s*({NUMBER})\s*(%?)", text)
    soc.extend(re.findall(rf"({NUMBER})\s*(%)\s*(?:初始\s*)?(?:soc|荷电状态)", text))
    if "soc" in text and not soc:
        raise ValueError("请明确初始 SOC，例如 SOC 80% 或 80% SOC。")
    initial_from_parameters = bool(re.search(r"参数集(?:的)?初始状态|默认初始浓度", text))
    if initial_from_parameters and soc:
        raise ValueError("请选择参数集初始状态或指定 SOC，两者只需填写一项。")
    deadlines = re.findall(rf"({NUMBER})\s*(小时|分钟|秒|(?:hours?|hrs?|h|minutes?|mins?|seconds?|secs?|s)(?![a-z]))", text)
    if any(len(found) > 1 for found in (temperatures, voltages, soc, deadlines)):
        raise ValueError("请为这一组任务分别指定一个温度、初始 SOC、截止电压和最长时长。")
    if voltages and not re.search(r"截止|截断|终止|(?:放电|直|c\s*)[到至]|cut[ -]?off|until", text):
        raise ValueError("请注明电压用途，例如“截止 2.8V”。")
    if re.search(r"\bkelvin\b|\d\s*k(?![a-z])|\d\s*°\s*f(?![a-z])", text):
        raise ValueError("请用摄氏温度，例如 25℃。")

    duration = 120.0
    if deadlines:
        amount, unit = deadlines[0]
        units = {"小时": 60, "分钟": 1, "秒": 1 / 60}
        duration = float(amount) * units.get(unit, 60 if unit.startswith("h") else 1 / 60 if unit.startswith("s") else 1)

    soc_pct = 100.0
    if soc:
        amount, suffix = soc[0]
        soc_pct = float(amount)
        if not suffix and 0 <= soc_pct <= 1:
            soc_pct *= 100

    assumed = [
        label for supplied, label in (
            (cells, "电芯参数集"), (temperatures, "温度"), (soc or initial_from_parameters, "初始 SOC"),
            (voltages, "截止电压"), (deadlines, "最长时长"),
        ) if not supplied
    ]
    geometry = []
    for field in GEOMETRY:
        matches = re.findall(rf"{field}\s*(?:为|=|:)?\s*({NUMBER})\s*(?:μm|um|微米)", text)
        if len(matches) > 1:
            raise ValueError(f"请只为{field}指定一个数值，或在工作台里创建多个方案。")
        if matches:
            geometry.append((field, float(matches[0])))
        elif field in text:
            raise ValueError(f"请注明{field}和单位，例如“{field} 80 μm”。")

    thermal = "lumped" if re.search(r"集总热|温升|\blumped\b", text) else "isothermal"
    return Plan(
        models[0] if models else recommended_model(rates), cell, rates,
        float(temperatures[0]) if temperatures else defaults.temperature_c,
        soc_pct, float(voltages[0]) if voltages else defaults.lower_voltage, duration,
        thermal, tuple(geometry), initial_from_parameters,
    ), assumed


def validate(plan: Plan) -> tuple[list[str], list[str]]:
    if plan.model not in MODELS or plan.thermal not in THERMAL:
        return ["请选择模型库中的放电模型和热模型。"], []
    if plan.cell not in cell_catalog():
        return ["请先选择或导入可用的电芯参数集。"], []
    sample = cell_values(plan.cell)
    errors, notes = [], []
    if not 1 <= len(plan.rates) <= 8 or any(not isfinite(rate * sample.capacity) or rate <= 0 for rate in plan.rates):
        errors.append("请输入 1–8 个有限且大于 0 的放电倍率。")
    if not isfinite(plan.initial_soc_pct) or (not plan.initial_from_parameters and not 0 < plan.initial_soc_pct <= 100):
        errors.append("放电的初始 SOC 必须大于 0%，且不超过 100%。")
    if not isfinite(plan.temperature_c) or plan.temperature_c <= -273.15:
        errors.append("温度必须为有限值且高于绝对零度。")
    if not sample.lower_voltage <= plan.cutoff_v < sample.upper_voltage:
        errors.append(f"截止电压应处于 {plan.cell} 参数集的 [{sample.lower_voltage:g}, {sample.upper_voltage:g}) V。")
    if not isfinite(plan.duration_min * 60) or plan.duration_min <= 0:
        errors.append("最长时长必须为有限且大于 0 的分钟数。")
    if any(name not in GEOMETRY or not isfinite(value) or value <= 0 for name, value in plan.geometry_um):
        errors.append("自定义电极和隔膜厚度必须为有限且大于 0 的数。")
    if plan.thermal == "lumped" and plan.cell not in LUMPED_CELLS:
        errors.append(f"{plan.cell} 缺少集总热求解所需的参数。请选择等温，或载入具备热参数的参数集。")

    if plan.rates and plan.model == "SPM" and max(plan.rates) > 0.5:
        notes.append("SPM 忽略电解液浓度和电势变化。若要判断这项近似的影响，可用 SPMe 或 DFN 对照。")
    if plan.rates and plan.model == "SPMe" and max(plan.rates) >= 2:
        notes.append("较高倍率下，可用 DFN 对照以评估 SPMe 的近似误差。")
    if plan.temperature_c != sample.temperature_c:
        notes.append(f"所设温度不同于参数集默认的 {sample.temperature_c:g} °C。需要同温实验数据评估参数适用性。")
    if plan.geometry_um:
        notes.append("已改动层厚。倍率仍以参数集的原标称容量换算，便于在相同电流下比较几何变体。")
    if plan.thermal == "lumped":
        notes.append("集总热模型给出平均电芯温度，沿用该参数集的热物性和散热条件。")
    if plan.cell.startswith("BPX-"):
        notes.extend(f"BPX 参数提示：{message}" for message in cell_catalog()[plan.cell].import_notes)
    return errors, notes


@dataclass
class DischargeRun:
    rate: float
    data: pd.DataFrame
    termination: str
    runtime_s: float | None = None
    model_info: dict | None = None


def model_snapshot(model, simulation) -> dict:
    """Record the symbolic equations and the parameterisation used in this solve."""
    parameters = {}
    for key, value in simulation.parameter_values.items():
        if callable(value):
            parameters[key] = getattr(value, "__name__", type(value).__name__)
        elif isinstance(value, (int, float, np.number)) and np.isfinite(value):
            parameters[key] = float(value)
        else:
            parameters[key] = str(value)
    return {
        "class": type(model).__name__,
        "options": {name: str(value) for name, value in model.options.items()},
        "submodels": {key: type(item).__name__ for key, item in model.submodels.items()},
        "differential": {str(k): str(v) for k, v in model.rhs.items()},
        "algebraic": {str(k): str(v) for k, v in model.algebraic.items()},
        "initial_conditions": {str(k): str(v) for k, v in model.initial_conditions.items()},
        "parameters": parameters,
        "mesh": {str(k): int(v) for k, v in simulation.var_pts.items()},
        "solver": type(simulation.solver).__name__,
        "rtol": float(simulation.solver.rtol),
        "atol": float(simulation.solver.atol),
    }


def solve(plan: Plan, rate: float) -> DischargeRun:
    errors, _ = validate(plan)
    if errors or rate not in plan.rates:
        raise ValueError(" ".join(errors) or "倍率未列在任务配置中。")
    start = perf_counter()
    options = {"thermal": plan.thermal}
    if plan.thermal == "lumped":
        options["heat of mixing"] = "true"
    models = {"SPM": pybamm.lithium_ion.SPM, "SPMe": pybamm.lithium_ion.SPMe, "DFN": pybamm.lithium_ion.DFN}
    model = models[plan.model](options)
    values = parameter_values(plan.cell)
    current = rate * cell_values(plan.cell).capacity
    temperature_k = plan.temperature_c + 273.15
    imposed = {
        "Current function [A]": current,
        "Lower voltage cut-off [V]": plan.cutoff_v,
        "Ambient temperature [K]": temperature_k,
        "Initial temperature [K]": temperature_k,
    }
    for key, value in imposed.items():
        values[key] = value
    values.update({GEOMETRY[label]: thickness / 1e6 for label, thickness in plan.geometry_um})
    simulation = pybamm.Simulation(model, parameter_values=values)
    initial_soc = None if plan.initial_from_parameters else plan.initial_soc_pct / 100
    solution = simulation.solve([0, plan.duration_min * 60], initial_soc=initial_soc)
    runtime = perf_counter() - start
    if solution.t[-1] <= 0:
        raise ValueError("没有有效的放电时间。请检查初始 SOC、倍率和截止电压。")

    time_s = np.unique(np.concatenate((solution.t, np.linspace(0, solution.t[-1], 401))))
    voltage = np.asarray(solution["Voltage [V]"](time_s), dtype=float)
    temperature = np.asarray(solution["X-averaged cell temperature [K]"](time_s), dtype=float) - 273.15
    if not np.isfinite(voltage).all() or not np.isfinite(temperature).all():
        raise ValueError("求解结果包含非有限端电压或温度。")
    capacity = current * time_s / 3600
    energy = np.concatenate(([0.0], np.cumsum((voltage[1:] + voltage[:-1]) / 2 * np.diff(capacity))))
    frame = pd.DataFrame({
        "c_rate": rate, "time_s": time_s, "voltage_v": voltage, "current_a": current,
        "capacity_ah": capacity, "energy_wh": energy, "temperature_c": temperature,
    })
    for electrode, column in (("negative", "negative_surface_mol_m3"), ("positive", "positive_surface_mol_m3")):
        variable = f"X-averaged {electrode} particle surface concentration [mol.m-3]"
        frame[column] = solution[variable](time_s)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("仿真数据中出现非有限值，请检查参数范围及求解设置。")
    return DischargeRun(rate, frame, str(solution.termination), runtime, model_snapshot(model, simulation))
