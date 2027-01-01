"""Save reproducible runs and compare time-aligned voltage data."""

import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from battery import DischargeRun, Plan, pybamm


RUNS_DB = Path(__file__).resolve().parent / "data" / "runs.sqlite3"


@dataclass
class ResearchRun:
    title: str
    request: str
    plan: Plan
    results: list[DischargeRun]
    failures: list[dict]
    evidence: list[dict]
    checks: list[str]
    created_at: str
    version: str
    record_id: int | None = None
    parent_id: int | None = None
    objective: str = ""

    @classmethod
    def record(cls, title, request, plan, results, failures, evidence, checks):
        return cls(
            title, request, plan, results, failures, evidence, checks,
            datetime.now().astimezone().isoformat(timespec="seconds"), pybamm.__version__,
        )

    def csv(self) -> bytes:
        if not self.results:
            return b""
        frame = pd.concat([result.data for result in self.results], ignore_index=True)
        return frame.to_csv(index=False).encode("utf-8-sig")

    def metadata(self) -> dict:
        return {
            "parent_id": self.parent_id,
            "objective": self.objective,
            "title": self.title,
            "request": self.request,
            "plan": asdict(self.plan),
            "created_at": self.created_at,
            "pybamm_version": self.version,
            "results": [
                {"rate": item.rate, "termination": item.termination, "rows": len(item.data),
                 "runtime_s": item.runtime_s, "model_info": item.model_info}
                for item in self.results
            ],
            "failures": self.failures,
            "evidence": self.evidence,
            "checks": self.checks,
        }

    def json(self) -> str:
        return json.dumps(self.metadata(), ensure_ascii=False, indent=2)


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL,
            setting TEXT NOT NULL, metadata TEXT NOT NULL, curves BLOB NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id),
            rate REAL NOT NULL, source TEXT NOT NULL, created TEXT NOT NULL,
            purpose TEXT NOT NULL, threshold REAL NOT NULL, fingerprint TEXT NOT NULL,
            measured BLOB NOT NULL, aligned BLOB NOT NULL, metrics TEXT NOT NULL,
            UNIQUE(run_id, rate, source, purpose, threshold, fingerprint)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS reproducibility (
            run_id INTEGER PRIMARY KEY REFERENCES runs(id),
            solver_source TEXT NOT NULL, bpx TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS model_groups (
            run_id INTEGER PRIMARY KEY REFERENCES runs(id), first_id INTEGER REFERENCES runs(id)
        )
    """)
    db.execute("CREATE INDEX IF NOT EXISTS by_curve ON assessments(fingerprint, purpose)")
    return db


def save_batch(runs: list[ResearchRun], path: Path = RUNS_DB) -> list[int]:
    from battery import read_bpx

    solver_source = Path(__file__).with_name("battery.py").read_text(encoding="utf-8")
    ids = []
    with closing(connect(path)) as db, db:
        for run in runs:
            bpx = read_bpx(run.plan.cell) if run.plan.cell.startswith("BPX-") else None
            setting = f"{run.plan.model} / {run.plan.cell} · {len(run.results)}/{len(run.plan.rates)} 工况完成"
            saved = db.execute(
                "INSERT INTO runs (title, created_at, setting, metadata, curves) VALUES (?, ?, ?, ?, ?)",
                (run.title, run.created_at, setting, run.json(), run.csv()),
            )
            db.execute("INSERT INTO reproducibility VALUES (?, ?, ?)", (saved.lastrowid, solver_source, bpx))
            ids.append(saved.lastrowid)
        if len(ids) > 1:
            db.executemany("INSERT INTO model_groups VALUES (?, ?)", [(number, ids[0]) for number in ids])
    return ids


def peers(record_id: int, path: Path = RUNS_DB) -> list[int]:
    with closing(connect(path)) as db:
        return [row[0] for row in db.execute("""
            SELECT run_id FROM model_groups WHERE first_id=(
                SELECT first_id FROM model_groups WHERE run_id=?
            ) AND run_id<>? ORDER BY run_id
        """, (record_id, record_id))]


def save(run: ResearchRun, path: Path = RUNS_DB) -> int:
    return save_batch([run], path)[0]


def list_runs(path: Path = RUNS_DB) -> list[tuple[int, str, str, str]]:
    if not path.is_file():
        return []
    with closing(connect(path)) as db:
        return db.execute("SELECT id, title, created_at, setting FROM runs ORDER BY id DESC").fetchall()


def validation_counts(path: Path = RUNS_DB) -> dict[int, int]:
    if not path.is_file():
        return {}
    with closing(connect(path)) as db:
        return dict(db.execute("SELECT run_id, COUNT(DISTINCT rate) FROM assessments GROUP BY run_id"))


def load(record_id: int, path: Path = RUNS_DB) -> ResearchRun:
    with closing(connect(path)) as db:
        row = db.execute("SELECT metadata, curves FROM runs WHERE id = ?", (record_id,)).fetchone()
    if row is None:
        raise ValueError("未找到这条运行记录。")
    metadata, curves = row
    meta = json.loads(metadata)
    settings = meta["plan"]
    settings["rates"] = tuple(settings["rates"])
    settings["geometry_um"] = tuple(tuple(item) for item in settings.get("geometry_um", ()))
    results = []
    if curves:
        table = pd.read_csv(BytesIO(curves))
        cursor = 0
        for item in meta["results"]:
            end = cursor + item["rows"]
            results.append(DischargeRun(
                item["rate"], table.iloc[cursor:end].reset_index(drop=True), item["termination"],
                item.get("runtime_s"), item.get("model_info"),
            ))
            cursor = end
    return ResearchRun(
        meta["title"], meta["request"], Plan(**settings), results, meta["failures"],
        meta["evidence"], meta["checks"], meta["created_at"], meta["pybamm_version"], record_id,
        meta.get("parent_id"), meta.get("objective", ""),
    )


def read_voltage(payload: bytes, rate: float) -> pd.DataFrame:
    if not payload or len(payload) > 10 * 1024 * 1024 or b"\0" in payload:
        raise ValueError("请上传不超过 10 MB 的非空文本 CSV。")
    try:
        rows = csv.reader(payload.decode("utf-8-sig").splitlines(), strict=True)
        header = next(rows)
        if len(header) != len(set(header)) or not {"time_s", "voltage_v"} <= set(header):
            raise ValueError
        if any(len(row) != len(header) for row in rows if row):
            raise ValueError
        raw = pd.read_csv(BytesIO(payload), encoding="utf-8-sig",
                          usecols=lambda name: name in ("time_s", "voltage_v", "c_rate"))
        if any(pd.api.types.is_bool_dtype(dtype) for dtype in raw.dtypes):
            raise ValueError
        measured = raw[["time_s", "voltage_v"]]
        measured = measured.astype(float).sort_values("time_s").reset_index(drop=True)
    except (KeyError, ValueError, StopIteration, csv.Error, OverflowError) as error:
        raise ValueError("请上传带有 time_s 和 voltage_v 两列的数值 CSV（UTF-8）。") from error
    if "c_rate" in raw and not np.allclose(pd.to_numeric(raw.c_rate, errors="coerce"), rate, rtol=1e-8, atol=0):
        raise ValueError("CSV 的 c_rate 与所选倍率不一致。请为每次验证提供同一倍率的实测曲线。")
    if len(measured) < 2 or not np.isfinite(measured.to_numpy()).all():
        raise ValueError("实验 CSV 需要至少两行有限的数值。")
    if measured["time_s"].duplicated().any() or measured["time_s"].min() < 0:
        raise ValueError("请上传单条放电曲线。时间戳应唯一且非负。")

    if not measured.voltage_v.between(0, 10, inclusive="neither").all():
        raise ValueError("单电芯电压应在 0 到 10 V 之间。请核对单位，毫伏值需除以 1000。")
    return measured.mask(measured == 0, 0.0)


def align_voltage(measured: pd.DataFrame, result: DischargeRun) -> pd.DataFrame:
    simulated = result.data
    lower, upper = simulated["time_s"].iloc[[0, -1]]
    overlap = measured.loc[measured["time_s"].between(lower, upper)].copy()
    if len(overlap) < 2:
        raise ValueError("仿真与实验时间范围内的共同采样点不足。请核对时间单位和零点。")
    overlap["simulated_v"] = np.interp(overlap["time_s"], simulated["time_s"], simulated["voltage_v"])
    overlap["residual_v"] = overlap["simulated_v"] - overlap["voltage_v"]
    return overlap


def compare_voltage(payload: bytes, result: DischargeRun) -> tuple[pd.DataFrame, float, float]:
    overlap = align_voltage(read_voltage(payload, result.rate), result)
    error = overlap.residual_v.to_numpy()
    return overlap, float(np.sqrt(np.mean(error ** 2))), float(np.mean(np.abs(error)))


@dataclass
class Assessment:
    rate: float
    source: str
    created: str
    purpose: str
    threshold: float
    measured: pd.DataFrame
    aligned: pd.DataFrame
    metrics: dict
    entry_id: int | None = None

    def summary(self) -> dict:
        return {
            "rate": self.rate, "source": self.source, "created": self.created,
            "purpose": self.purpose, "rmse_limit_mv": self.threshold or None,
            **self.metrics,
        }


def assess(result: DischargeRun, payload: bytes, source: str, purpose: str, threshold: float) -> Assessment:
    if purpose not in {"模型对照", "参数标定", "独立验证"}:
        raise ValueError("请选择实测数据用途。")
    if not source.strip() or not isfinite(threshold) or threshold < 0:
        raise ValueError("请提供实测来源，RMSE 目标需为有限的非负数。")
    measured = read_voltage(payload, result.rate)
    aligned = align_voltage(measured, result)
    errors = aligned.residual_v.to_numpy() * 1000
    peak = int(np.argmax(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    if len(aligned) < len(measured):
        verdict = "部分覆盖，限重叠区间"
    elif not threshold:
        verdict = "未设目标"
    else:
        verdict = "达到 RMSE 目标" if rmse <= threshold else "超出 RMSE 目标"
    metrics = {
        "rmse_mv": rmse, "mae_mv": float(np.mean(np.abs(errors))),
        "bias_mv": float(np.mean(errors)), "max_abs_mv": float(abs(errors[peak])),
        "peak_time_s": float(aligned.time_s.iloc[peak]), "used": len(aligned),
        "total": len(measured), "start_s": float(aligned.time_s.iloc[0]),
        "end_s": float(aligned.time_s.iloc[-1]), "verdict": verdict,
    }
    return Assessment(result.rate, source.strip(), datetime.now().astimezone().isoformat(timespec="seconds"),
                      purpose, threshold, measured, aligned, metrics)


def save_assessment(record_id: int, item: Assessment, path: Path = RUNS_DB) -> int:
    measured = item.measured.to_csv(index=False).encode("utf-8")
    fingerprint = sha256(measured).hexdigest()
    identity = (record_id, item.rate, item.source, item.purpose, item.threshold, fingerprint)
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if item.purpose == "独立验证" and db.execute(
            "SELECT 1 FROM assessments WHERE fingerprint=? AND purpose<>? LIMIT 1",
            (fingerprint, item.purpose),
        ).fetchone():
            raise ValueError("该实测曲线已用于对照或标定。请改用独立数据。")
        db.execute("""
            INSERT INTO assessments
            (run_id, rate, source, purpose, threshold, fingerprint, created, measured, aligned, metrics)
            VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING
        """, (*identity, item.created, measured, item.aligned.to_csv(index=False).encode("utf-8"),
              json.dumps(item.metrics, ensure_ascii=False, allow_nan=False)))
        return db.execute("""
            SELECT id FROM assessments WHERE run_id=? AND rate=? AND source=?
            AND purpose=? AND threshold=? AND fingerprint=?
        """, identity).fetchone()[0]


def assessments(record_id: int, path: Path = RUNS_DB) -> list[Assessment]:
    with closing(connect(path)) as db:
        rows = db.execute("""
            SELECT id, rate, source, created, purpose, threshold, measured, aligned, metrics
            FROM assessments WHERE run_id=? ORDER BY id DESC
        """, (record_id,)).fetchall()
    return [
        Assessment(rate, source, created, purpose, threshold,
                   pd.read_csv(BytesIO(measured)),
                   pd.read_csv(BytesIO(aligned)), json.loads(metrics), number)
        for number, rate, source, created, purpose, threshold, measured, aligned, metrics in rows
    ]


def benchmark(runs: list[ResearchRun], item: Assessment) -> pd.DataFrame:
    """Score models on exactly the same experimental samples."""
    curves = []
    for run in runs:
        curve = next((result for result in run.results if result.rate == item.rate), None)
        if curve is None:
            raise ValueError(f"记录 #{run.record_id} 缺少 {item.rate:g}C 的有效曲线。")
        curves.append(curve)
    if len({run.plan.cell for run in runs}) != 1 or len({run.plan.temperature_c for run in runs}) != 1:
        raise ValueError("误差对比需要相同的电芯参数集和环境温度。")
    initial_states = {None if r.plan.initial_from_parameters else r.plan.initial_soc_pct for r in runs}
    currents = [curve.data.current_a.iloc[0] for curve in curves]
    if len(initial_states) != 1 or not np.allclose(currents, currents[0], rtol=1e-8, atol=0):
        raise ValueError("初始状态或放电电流不同，仅展示曲线，不进行误差排名。")
    start = max(curve.data.time_s.iloc[0] for curve in curves)
    end = min(curve.data.time_s.iloc[-1] for curve in curves)
    common = item.measured.loc[item.measured.time_s.between(start, end)]
    rows = []
    for run, curve in zip(runs, curves):
        aligned = align_voltage(common, curve)
        errors = aligned.residual_v.to_numpy() * 1000
        rows.append({
            "记录": f"#{run.record_id} · {run.plan.model}",
            "RMSE / mV": float(np.sqrt(np.mean(errors ** 2))),
            "MAE / mV": float(np.mean(np.abs(errors))),
            "共同点数": len(common), "实测总点数": len(item.measured),
            "建模与求解 / s": curve.runtime_s,
        })
    return pd.DataFrame(rows)


def ecker_voltage(rate: float) -> bytes:
    if rate not in (1, 5):
        raise ValueError("公开的 Ecker 恒流放电数据只包括 1C 和 5C。")
    path = pybamm.DataLoader().get_data(f"Ecker_{rate:g}C.csv")
    return pd.read_csv(path, header=None, names=["time_s", "voltage_v"]).to_csv(index=False).encode("utf-8")
