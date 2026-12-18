"""実験の結果の集計（SPEC 12.5節の run_summary.csv）と、表・図1〜11。

experiment.py が runs/ に置いた1回ずつの記録を読み、歩数・医療費（health.py）を計算して表にする。
歩数・医療費の設定は後処理なので、感度分析の health の行もここで計算する。
途中まで回した結果でも、そろっている分だけで表と図を作る。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import health as H
from .experiment import Group, job_key, load_groups
from .params import load_params

PERSONAS = ["A", "D", "B", "C"]
STAGES = ["前期", "後期"]
COEF_MAIN = 0.065


# ------------------------------------------------------------------ 読み込み


class Store:
    def __init__(self, folder: Path):
        self.runs = folder / "runs"

    def done(self, key: str) -> bool:
        return (self.runs / f"{key}.json").exists()

    @lru_cache(maxsize=256)
    def arrays(self, key: str) -> SimpleNamespace:
        """1回の実行の記録。町・住民・希望（S0 の記録にだけある）は、同じ設定・seed の S0 から補う。"""
        z = np.load(self.runs / f"{key}.npz")
        a = {k: z[k] for k in z.files}
        if "walk_dm" in a:
            a["walk_m"] = a.pop("walk_dm").astype(float) / 10.0
        if "success" not in a:
            a["success"] = a["mode"] != 0
        if "persona" not in a:
            s0 = self.arrays(self.meta(key)["s0_key"])
            for k, v in vars(s0).items():
                a.setdefault(k, v)
        return SimpleNamespace(**a)

    @lru_cache(maxsize=4096)
    def meta(self, key: str) -> dict:
        return json.loads((self.runs / f"{key}.json").read_text(encoding="utf-8"))


def _pop(a: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(walk_speed=a.walk_speed.astype(float), persona=a.persona, is_old=a.is_old,
                           spur=a.spur.astype(float), max_walk=a.max_walk.astype(float))   # DRT の対象者の歩数に使う


def _steps(ps, a: SimpleNamespace, w_bar: float) -> np.ndarray:
    from .simulate import MODES
    o = SimpleNamespace(success=a.success, mode=a.mode, walk_m=a.walk_m.astype(float))
    return H.steps_from_params(ps, o, _pop(a), MODES, w_bar).mean(axis=1)


def _w_bar(ps, a0: SimpleNamespace) -> float:
    from .simulate import MODE
    return H.mean_bus_walk_steps(a0.success, a0.mode, a0.walk_m.astype(float), a0.walk_speed.astype(float),
                                 float(ps.get("steps_per_min")), MODE["bus"])


# ------------------------------------------------------------------ run_summary.csv（1行1実行）


def run_rows(folder: Path) -> pd.DataFrame:
    store = Store(folder)
    ps0 = load_params()
    rows = []
    for g in load_groups(folder):
        ps = load_params(overrides=g.overrides)
        coefs = H.coefficients(ps)
        seeds = sorted({int(k.split("/")[1]) for k in g.jobs})
        for seed in seeds:
            k0, _ = job_key(ps0, "S0", seed, g.overrides, None)
            if not store.done(k0):
                continue
            a0 = store.arrays(k0)
            wb = _w_bar(ps, a0)
            s0 = _steps(ps, a0, wb)
            n0 = H.outing_days(a0.success)
            nc0 = H.center_days(a0.success, a0.center)
            for sc in ["S0", "S1", "S2", "S3"]:
                key = g.jobs.get(f"{sc}/{seed}")
                if key is None or not store.done(key):
                    continue
                a = a0 if sc == "S0" else store.arrays(key)
                meta = store.meta(key)
                rows.append(_row(g, sc, seed, a, n0, s0, wb, ps, coefs, meta, nc0))
    return pd.DataFrame(rows)


def _row(g: Group, sc: str, seed: int, a, n0, s0, wb, ps, coefs, meta, nc0=None) -> dict:
    n = H.outing_days(a.success)
    nc = H.center_days(a.success, a.center)
    s = s0 if sc == "S0" else _steps(ps, a, wb)
    per, old = a.persona, a.is_old
    days = a.success.shape[1]          # 基本は28日（--days で変えたときも週あたりを正しく出す、監査 F4）
    row = {"実験": g.kind, "設定": g.name, "パラメータ": g.param, "値": g.label, "シナリオ": sc, "master_seed": seed,
           "上書き": json.dumps({k: v for k, v in g.overrides.items() if not k.startswith("theta")},
                              ensure_ascii=False, default=str),
           "配車": "" if sc == "S0" else (meta["info"].get("dispatch_method") or ""),
           "台数": meta["info"].get("n_vehicles"),
           "閉じこもりの割合": float(H.closed_in(n).mean())}
    for p in PERSONAS:
        row[f"閉じこもりの割合_{p}"] = float(H.closed_in(n[per == p]).mean())
    row["週あたり外出日数"] = float(H.weekly_outings(n, days).mean())
    row["中心部への週あたり外出日数"] = float(H.weekly_outings(nc, days).mean())
    for p in PERSONAS:
        row[f"中心部への週あたり外出日数_{p}"] = float(H.weekly_outings(nc[per == p], days).mean())
    row["1日の平均歩数"] = float(s.mean())
    row["S0との差の歩数"] = float((s - s0).mean())
    row["閉じこもりの割合の変化"] = float(H.closed_in(n).mean() - H.closed_in(n0).mean())
    for p in PERSONAS:      # 同じ町（同じ seed）の S0 との差（対応のある差）
        row[f"閉じこもりの割合の変化_{p}"] = float(H.closed_in(n[per == p]).mean() - H.closed_in(n0[per == p]).mean())
    # 外出の機会（主な指標、12/18）：外出できた日数の S0 との差。閉じこもりはその一つの切り口
    yr = 365.0 / days
    dn = n - n0
    row["週あたり外出日数の変化"] = float(H.weekly_outings(dn, days).mean())
    row["外出日数の増加（町全体、日/年）"] = float(dn.sum() * yr)
    row["外出が増えた人数"] = int((dn > 0).sum())
    row["外出が減った人数"] = int((dn < 0).sum())
    if nc0 is not None:
        row["中心部への週あたり外出日数の変化"] = float(H.weekly_outings(nc - nc0, days).mean())
    for p in PERSONAS:
        m = per == p
        row[f"週あたり外出日数_{p}"] = float(H.weekly_outings(n[m], days).mean())
        row[f"週あたり外出日数の変化_{p}"] = float(H.weekly_outings(dn[m], days).mean())
        row[f"外出日数の増加_{p}（町全体、日/年）"] = float(dn[m].sum() * yr)
        if nc0 is not None:
            row[f"中心部への週あたり外出日数の変化_{p}"] = float(H.weekly_outings(nc[m] - nc0[m], days).mean())
    esc, bec = H.escaped_and_became(n0, n)
    row["閉じこもりから抜け出した人数"] = int(esc.sum())
    row["閉じこもりになった人数"] = int(bec.sum())
    for p in PERSONAS:
        row[f"抜け出した人数_{p}"] = int(esc[per == p].sum())
        row[f"なった人数_{p}"] = int(bec[per == p].sum())
    for kind, c in coefs:
        sav = H.yearly_saving(s, s0, c)
        row[f"医療費抑制額_{c}_前期"] = float(sav[~old].sum())
        row[f"医療費抑制額_{c}_後期"] = float(sav[old].sum())
        row[f"医療費抑制額_{c}_計"] = float(sav.sum())
    sav = H.yearly_saving(s, s0, COEF_MAIN)
    for p in PERSONAS:
        row[f"1人あたり抑制額_{p}"] = float(sav[per == p].mean())
        row[f"人数_{p}"] = int((per == p).sum())
    row["人数"] = int(len(per))
    d = meta.get("drt") or {}
    row["DRT対象の希望（往復/日）"] = d.get("DRT対象の希望（往復/日）")
    row["DRT予約（往復/日）"] = d.get("うち予約できる（往復/日）")
    row["DRT成立（往復/日）"] = d.get("成立（往復/日）")
    row["成立率"] = d.get("成立率（予約できる人）")
    for r in ["cannot_book", "no_drt", "no_return_drt", "no_feeder", "no_feeder_time", "no_return"]:
        row[f"不成立_{r}（/日）"] = d.get(f"不成立：{r}（/日）")
    row["平均待ち時間（分）"] = d.get("平均待ち時間（分）")
    row["平均乗車時間（分）"] = d.get("平均乗車時間（分、往復）")
    row["総走行距離（km/日）"] = d.get("総走行距離（km/日）")
    row["座席占有率"] = d.get("座席占有率（走行距離で重み）")
    row["計算時間（秒）"] = meta.get("seconds")
    return row


# ------------------------------------------------------------------ 集計の表


def _ci(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna().astype(float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return float(x.mean()), float(x.quantile(0.025)), float(x.quantile(0.975))


def base_table(rs: pd.DataFrame) -> pd.DataFrame:
    """基本実験：シナリオごとの平均と 2.5%・97.5% 点（SPEC 12.2節）。"""
    b = rs[rs["実験"] == "base"]
    cols = [c for c in b.columns if c not in ("実験", "設定", "パラメータ", "値", "シナリオ", "master_seed", "上書き",
                                               "配車", "計算時間（秒）")]
    out = []
    for sc, d in b.groupby("シナリオ"):
        for c in cols:
            m, lo, hi = _ci(pd.to_numeric(d[c], errors="coerce"))
            out.append({"シナリオ": sc, "指標": c, "平均": m, "2.5%": lo, "97.5%": hi, "回数": int(d[c].notna().sum())})
    t = pd.DataFrame(out)
    return t.pivot(index="指標", columns="シナリオ", values="平均").reindex(cols) if len(t) else t, t


def sensitivity_table(rs: pd.DataFrame, flags: dict[str, bool] | None = None) -> pd.DataFrame:
    """感度分析：S2−S0・S3−S0 の閉じこもりの割合の変化と町全体の医療費抑制額（係数0.065）の、seed の平均。
    flags（設定の名前 → キャリブレーションが許容差に収まったか）で収まらなかった行は「参考」を真にする。"""
    flags = flags or {}
    s = rs[(rs["実験"] == "sensitivity") & rs["シナリオ"].isin(["S2", "S3"])]
    rows = []
    for (name, sc), d in s.groupby(["設定", "シナリオ"], sort=False):
        rows.append({"設定": name, "パラメータ": d["パラメータ"].iloc[0], "値": d["値"].iloc[0], "シナリオ": sc,
                     "配車": d["配車"].iloc[0], "回数": len(d),
                     "閉じこもりの割合の変化（ポイント）": d["閉じこもりの割合の変化"].mean() * 100,
                     "町全体の医療費抑制額（万円/年）": d[f"医療費抑制額_{COEF_MAIN}_計"].mean() / 1e4,
                     "成立率": pd.to_numeric(d["成立率"], errors="coerce").mean(),
                     "閉じこもりの割合": d["閉じこもりの割合"].mean(),
                     "参考": not flags.get(name, True)})
    return pd.DataFrame(rows)


def fleet_table(rs: pd.DataFrame) -> pd.DataFrame:
    f = rs[(rs["実験"] == "fleet")]
    rows = []
    for (n, sc), d in f.groupby(["台数", "シナリオ"]):
        r = {"台数": int(n), "シナリオ": sc, "回数": len(d), "配車": d["配車"].iloc[0]}
        for c in ["成立率", "閉じこもりの割合", "閉じこもりの割合_C", "閉じこもりの割合の変化_C", "中心部への週あたり外出日数_C",
                  "総走行距離（km/日）", f"医療費抑制額_{COEF_MAIN}_計"]:
            m, lo, hi = _ci(pd.to_numeric(d[c], errors="coerce") if c in d else pd.Series(dtype=float))
            r[c] = m
            r[c + "_lo"] = lo
            r[c + "_hi"] = hi
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["シナリオ", "台数"]) if rows else pd.DataFrame()


def vehicles_needed(ft: pd.DataFrame, target: float, sc: str) -> float:
    """成立率が target に届く台数（台数の間は直線で補う）。届かなければ nan。"""
    d = ft[ft["シナリオ"] == sc].sort_values("台数")
    x, y = d["台数"].to_numpy(float), d["成立率"].to_numpy(float)
    for i in range(len(x)):
        if y[i] >= target:
            if i == 0:
                return float(x[0])
            return float(x[i - 1] + (target - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return np.nan


# ------------------------------------------------------------------ 全部


def make_all(folder: Path) -> None:
    from . import figures as F
    folder = Path(folder)
    rs = run_rows(folder)
    if rs.empty:
        print("まだ結果がありません")
        return
    rs.to_csv(folder / "run_summary.csv", index=False, encoding="utf-8-sig")
    tables, figs = folder / "tables", folder / "figures"
    tables.mkdir(exist_ok=True)
    figs.mkdir(exist_ok=True)
    wide, long = base_table(rs)
    if len(long):
        wide.to_csv(tables / "base_summary.csv", encoding="utf-8-sig")
        long.to_csv(tables / "base_summary_ci.csv", index=False, encoding="utf-8-sig")
    from .experiment import calibration_flags
    st = sensitivity_table(rs, calibration_flags(folder))
    st.to_csv(tables / "sensitivity.csv", index=False, encoding="utf-8-sig")
    ft = fleet_table(rs)
    ft.to_csv(tables / "fleet.csv", index=False, encoding="utf-8-sig")
    made = F.experiment_figures(folder, rs, st, ft, figs, tables)
    print(f"run_summary.csv：{len(rs)} 行。図：{', '.join(made)}")
    if len(long):
        show = ["閉じこもりの割合", "閉じこもりの割合_C", "中心部への週あたり外出日数_C", "1日の平均歩数",
                f"医療費抑制額_{COEF_MAIN}_計", "成立率", "総走行距離（km/日）"]
        print("\n== 基本実験（平均）")
        print(wide.reindex(show).to_string(float_format=lambda x: f"{x:,.4g}"))
