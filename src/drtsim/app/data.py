"""画面に出すデータを実験のフォルダから読む。図は大きさを変えて描き直す（描いた図はフォルダに取っておく）。"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUTPUTS = ROOT / "outputs"

SCENARIOS = ["S0", "S1", "S2", "S3"]
COEFS = ["0.065", "0.072", "0.0015", "0.0044"]
PERSONAS = ["A", "B", "C", "D"]

# 図の一覧：キー, 番号, 名前, 大きさを変えて描き直せるか
FIGURES = [
    ("fig1_region", "図1", "仮想の町の地図", True),
    ("fig2_calibration", "図2", "外出の頻度の再現", False),
    ("fig3_closed_in", "図3", "閉じこもりの割合", True),
    ("fig3b_closed_in_diff", "図3b", "閉じこもりの割合のS0との差", True),
    ("fig3c_outing_gain", "図3c", "外出の機会の増え方", True),
    ("fig4_escaped", "図4", "抜け出した人数", True),
    ("fig5_saving_dist", "図5", "1人あたり抑制額の分布", False),
    ("fig6_town_saving", "図6", "町全体の抑制額", True),
    ("fig7_fleet", "図7", "台数と成立率", True),
    ("fig8_tornado_S3", "図8", "感度分析（S3）", True),
    ("fig8b_tornado_S2", "図8b", "感度分析（S2）", True),
    ("fig9_representatives", "図9", "代表の4人", False),
    ("fig10_tabu", "図10", "タブー探索の収束", False),
    ("fig11_s2_s3", "図11", "S2とS3の比較", True),
    ("fig12_realistic_fleet", "図12", "現実的な規模：台数と抑制額", True),
    ("fig13_realistic_scale", "図13", "利用回数と抑制額（上限も）", True),
    ("fig14_realistic_users", "図14", "登録した人の外出", True),
    ("fig15_realistic_benchmark", "図15", "実績とモデルの合わせ方", True),
]
REAL_KEYS = {"fig12_realistic_fleet", "fig13_realistic_scale", "fig14_realistic_users", "fig15_realistic_benchmark"}
SIZES = ["slide_full", "slide_half", "paper"]
FORMATS = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}

_lock = threading.Lock()     # matplotlib は同時に1枚ずつ


# ------------------------------------------------------------------ フォルダ

def folders() -> list[dict]:
    out = []
    for d in sorted(OUTPUTS.glob("*_experiment"), reverse=True):
        st = d / "state.json"
        total = done = 0
        method = ""
        if st.exists():
            s = json.loads(st.read_text(encoding="utf-8"))
            method = s.get("method", "")
            keys = {k for g in s.get("groups", []) for k in g.get("jobs", {}).values()}
            total = len(keys)
            runs = d / "runs"
            done = sum(1 for k in keys if (runs / f"{k}.json").exists()) if runs.exists() else 0
        stamp = d.name.split("_")
        label = f"{int(stamp[0][4:6])}月{int(stamp[0][6:8])}日 {stamp[1][:2]}:{stamp[1][2:4]}" if len(stamp) > 2 else d.name
        out.append({"name": d.name, "label": label, "done": done, "total": total, "method": method,
                    "has_summary": (d / "run_summary.csv").exists()})
    return out


def folder_path(name: str | None) -> Path:
    if name:
        p = (OUTPUTS / name).resolve()
        if p.parent != OUTPUTS.resolve() or not p.is_dir():
            raise ValueError("そのフォルダはありません")
        return p
    fs = sorted(OUTPUTS.glob("*_experiment"))
    if not fs:
        raise ValueError("まだ実験のフォルダがありません")
    return fs[-1]


# ------------------------------------------------------------------ 表

def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def load_rs(folder: Path) -> pd.DataFrame:
    p = folder / "run_summary.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, encoding="utf-8-sig")


def results(folder: Path) -> dict:
    """基本実験の指標：{指標: {シナリオ: {mean, lo, hi, n}}}。"""
    p = folder / "tables" / "base_summary_ci.csv"
    if not p.exists():
        return {"ready": False}
    t = pd.read_csv(p, encoding="utf-8-sig")
    m: dict[str, dict] = {}
    for r in t.itertuples(index=False):
        m.setdefault(r[1], {})[r[0]] = {"mean": _num(r[2]), "lo": _num(r[3]), "hi": _num(r[4]), "n": int(r[5])}
    return {"ready": True, "metrics": m, "scenarios": [s for s in SCENARIOS if any(s in v for v in m.values())]}


# ------------------------------------------------------------------ 図

def figure_list(folder: Path) -> list[dict]:
    figs = folder / "figures"
    rs = load_rs(folder)
    kinds = set(rs["実験"]) if len(rs) else set()
    out = []
    for key, num, name, redraw in FIGURES:
        has_file = (figs / f"{key}.png").exists()
        if key.startswith("fig7"):
            can = "fleet" in kinds
        elif key.startswith("fig8"):
            can = "sensitivity" in kinds
        elif key == "fig1_region":
            can = True
        elif key in REAL_KEYS:
            from .. import realistic as RL
            can = RL.ready()
            has_file = has_file or (RL.OUT / "figures" / f"{key}.png").exists()
        else:
            can = redraw and "base" in kinds
        if has_file or can:
            out.append({"key": key, "num": num, "name": name, "redraw": bool(can and redraw)})
    return out


def _cache_path(folder: Path, key: str, size: str, fmt: str) -> Path:
    return folder / "figures" / "app" / f"{key}_{size}.{fmt}"


def figure(folder: Path, key: str, size: str, fmt: str) -> bytes:
    if fmt not in FORMATS or size not in SIZES or key not in {f[0] for f in FIGURES}:
        raise ValueError("図の指定が正しくありません")
    if key in REAL_KEYS:
        return _real_figure(key, size, fmt)
    redraw = {f["key"]: f["redraw"] for f in figure_list(folder)}.get(key, False)
    stock = folder / "figures" / f"{key}.{fmt}"
    if not redraw or (size == "paper" and stock.exists() and key in ("fig1_region",)):
        if stock.exists():
            return stock.read_bytes()
        raise ValueError("この図はまだできていません")
    cache = _cache_path(folder, key, size, fmt)
    src = folder / "run_summary.csv"
    if cache.exists() and (not src.exists() or cache.stat().st_mtime >= src.stat().st_mtime):
        return cache.read_bytes()
    with _lock:
        fig = _draw(folder, key, size)
        from .. import figures as F
        data = F.to_bytes(fig, fmt)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(data)
    return data


def _real_figure(key: str, size: str, fmt: str) -> bytes:
    """現実的な規模の図（図12〜15）。結果は実験のフォルダではなく outputs/realistic にある。"""
    from .. import figures as F
    from .. import realistic as RL
    if not RL.ready():
        raise ValueError("現実的な規模の計算がまだです。「シナリオ実行」で回してください")
    cache = RL.OUT / "figures" / "app" / f"{key}_{size}.{fmt}"
    src = RL.OUT / "by_vehicles.csv"
    if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime:
        return cache.read_bytes()
    with _lock:
        data = F.to_bytes(RL.draw(key, size), fmt)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(data)
    return data


def realistic() -> dict:
    from .. import realistic as RL
    return RL.app_data()


def _draw(folder: Path, key: str, size: str):
    from .. import figures as F
    from .. import health as H
    from ..params import load_params
    from ..experiment import calibration_flags
    from ..results import fleet_table, sensitivity_table

    ps = load_params()
    if key == "fig1_region":
        from ..population import settlement_counts
        from ..simulate import build_world
        w = build_world(ps, 1)
        return F.fig_region(w.region, settlement_counts(w.pop, w.region.n_settlements), size=size,
                            caption="master_seed=1")
    rs = load_rs(folder)
    base = rs[rs["実験"] == "base"]
    n_by = base.groupby("シナリオ")["master_seed"].nunique().to_dict()
    cap_n = "、".join(f"{k} {v}回" for k, v in sorted(n_by.items()))
    if key == "fig3_closed_in":
        return F.fig_closed_in(base, size=size, caption=f"{cap_n}。点は平均、線は2.5〜97.5%点")
    if key == "fig3c_outing_gain":
        if "週あたり外出日数の変化_C" not in base:
            raise ValueError("この結果のフォルダは古い集計です。「表と図を作り直す」を押してから描いてください")
        return F.fig_outing_gain(base, size=size, caption=f"{cap_n}。点は平均、線は2.5〜97.5%点")
    if key == "fig3b_closed_in_diff":
        if "閉じこもりの割合の変化_C" not in base:
            raise ValueError("この結果のフォルダは古い集計です。「表と図を作り直す」を押してから描いてください")
        return F.fig_closed_in_diff(base, size=size, caption=f"{cap_n}。点は平均、線は2.5〜97.5%点")
    if key == "fig4_escaped":
        return F.fig_escaped(base, size=size, caption=f"{cap_n}の平均。右の線は抜け出した人数の2.5〜97.5%点")
    if key == "fig6_town_saving":
        return F.fig_town_saving(base, H.coefficients(ps), size=size, caption=f"{cap_n}。棒は平均、線は2.5〜97.5%点")
    ft = fleet_table(rs)
    if key == "fig7_fleet":
        n_auto = int(base[base["シナリオ"] == "S2"]["台数"].iloc[0])
        meth = "、".join(sorted(set(ft["配車"])))
        return F.fig_fleet(ft, n_auto, size=size,
                           caption=f"master_seed 1〜{int(ft['回数'].max())}（配車：{meth}）。帯は2.5〜97.5%点")
    if key.startswith("fig8"):
        st = sensitivity_table(rs, calibration_flags(folder))
        sc, num = ("S3", "8") if key == "fig8_tornado_S3" else ("S2", "8b")
        d = st[st["シナリオ"] == sc]
        meth = "、".join(sorted(set(d["配車"].dropna())))
        f = F.fig_tornado(st, sc, number=num, size=size,
                          caption=f"master_seed 1〜{int(d['回数'].max())} の平均（配車：{meth}）")
        if f is None:
            raise ValueError("感度分析の結果がまだありません")
        return f
    if key == "fig11_s2_s3":
        seeds = sorted(base["master_seed"].unique())
        return F.fig_s2_s3(F.s2_s3_items(base, ft), size=size,
                           caption=f"基本実験の平均（master_seed {seeds[0]}〜{seeds[-1]}）。必要な台数は図7の台数の実験から直線で補った値")
    raise ValueError("この図は描き直せません")


# ------------------------------------------------------------------ 進み具合

KIND_NAMES = {"base": "基本の実験", "sensitivity": "感度分析", "fleet": "台数の実験"}


def progress(folder: Path) -> dict:
    """部分ごとの済み／全部の件数と、最後に結果を保存した時刻。"""
    st = folder / "state.json"
    if not st.exists():
        return {"parts": [], "done": 0, "total": 0, "last_saved": None}
    s = json.loads(st.read_text(encoding="utf-8"))
    runs = folder / "runs"
    seen: set[str] = set()
    parts = []
    for kind in ("base", "sensitivity", "fleet"):
        keys = {k for g in s.get("groups", []) if g.get("kind") == kind for k in g.get("jobs", {}).values()} - seen
        seen |= keys
        if keys:
            done = sum(1 for k in keys if (runs / f"{k}.json").exists())
            parts.append({"kind": kind, "name": KIND_NAMES[kind], "done": done, "total": len(keys)})
    last = max((p.stat().st_mtime for p in runs.glob("*.json")), default=None) if runs.exists() else None
    summ = folder / "run_summary.csv"
    return {"parts": parts, "done": sum(p["done"] for p in parts), "total": sum(p["total"] for p in parts),
            "last_saved": last, "summary_time": summ.stat().st_mtime if summ.exists() else None,
            "method": s.get("method", "")}


# ------------------------------------------------------------------ 町と住民

def _records(p: Path) -> list[dict]:
    if not p.exists():
        return []
    t = pd.read_csv(p, encoding="utf-8-sig")
    return [{k: (_num(v) if isinstance(v, float) else v) for k, v in r.items()} for r in t.to_dict("records")]


def town(folder: Path) -> dict:
    from ..params import load_params
    ps = load_params()
    facts = [("人口", f"{int(ps.get('population_total')):,}人"), ("集落", f"{int(ps.get('n_settlements'))}か所"),
             ("面積", f"{ps.get('area_km2'):,.0f}km²"), ("シミュレーションの日数", f"{int(ps.get('n_days'))}日")]
    return {"facts": [{"label": a, "value": b} for a, b in facts],
            "personas": _records(folder / "tables" / "table1_personas.csv"),
            "reps": _records(folder / "tables" / "representatives.csv")}


# ------------------------------------------------------------------ 感度分析

def sensitivity(folder: Path) -> dict:
    from ..figures import PARAM_LABELS
    from ..experiment import calibration_flags
    from ..results import sensitivity_table
    rs = load_rs(folder)
    st = sensitivity_table(rs, calibration_flags(folder)) if len(rs) else pd.DataFrame()
    rows = [] if st.empty else [{k: (_num(v) if isinstance(v, float) else v) for k, v in r.items()}
                                for r in st.to_dict("records")]
    for r in rows:
        r["名前"] = PARAM_LABELS.get(r.get("パラメータ"), r.get("パラメータ") or "")
    part = next((p for p in progress(folder)["parts"] if p["kind"] == "sensitivity"), None)
    return {"rows": rows, "progress": part}


# ------------------------------------------------------------------ 設定値

SECTION_NAMES = {"run": "実行の条件", "region": "仮想の町", "population": "住民", "demand": "外出の希望",
                 "fixed_route": "路線バス", "drt": "DRT", "calibration": "キャリブレーション",
                 "health": "歩数と医療費", "validation": "検証"}
STATUS_NAMES = {"adopted": "出典の値", "provisional": "暫定", "assumed": "仮定", "calibrated": "キャリブレーション",
                "tbd": "未定"}


def params() -> dict:
    import yaml
    raw = yaml.safe_load((ROOT / "configs" / "params.yaml").read_text(encoding="utf-8"))
    sections = []
    for sec, items in raw.items():
        if sec == "meta" or not isinstance(items, dict):
            continue
        rows = []
        for key, it in items.items():
            if not isinstance(it, dict) or "value" not in it:
                continue
            rows.append({"key": key, "value": it.get("value"), "unit": it.get("unit") or "",
                         "source": it.get("source") or "", "status": it.get("status") or "",
                         "range": it.get("range")})
        sections.append({"key": sec, "name": SECTION_NAMES.get(sec, sec), "items": rows})
    return {"version": str((raw.get("meta") or {}).get("version", "")), "sections": sections,
            "status_names": STATUS_NAMES}
