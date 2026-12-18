"""現実的な規模のシナリオ（12/18、PLAN 10章）。

基本実験は、DRT の対象者（枝道を歩けない人）が中心部に行きたい日には毎回 DRT を使う「潜在需要の上限」。
ここでは対象者のうち登録して使う人の割合（drt_register_share）を下げ、台数は今のルール（auto：見込みの
予約件数 ÷ 1台あたり 26.3件）と、1〜8台のそれぞれで回して S0 との差を測る。登録した人は今と同じ頻度で使う。
登録の割合は、実績の人口あたり年間利用回数に合わせて、紫波町並み 4%・筑前町並み 1.5% とする。台数は 2〜5台の幅で示す。

    uv run python -m drtsim.realistic run --jobs 4     # 計算（30町、止めても続きから）と図
    uv run python -m drtsim.realistic figures          # 図12〜15 だけ作り直す

結果は outputs/realistic/ に、1回ずつの json と、まとめ（by_vehicles.csv・summary.csv）、図（figures/）を書く。
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "realistic"
MAIN = ROOT / "outputs" / "20261217_021732_experiment"     # 上限（基本実験）の結果
SHARES = [0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
VEHICLES = list(range(1, 9))
TARGET_SUCCESS = 0.90
LEVELS = {"shiwa": ("紫波町並みの利用（登録 4%）", 0.04), "chikuzen": ("筑前町並みの利用（登録 1.5%）", 0.015)}
SHOW_VEHICLES = [2, 3, 4, 5]
SEEDS = range(1, 31)
COND = "S3 補完型、master_seed 1〜30（30町）、係数0.065円/歩・日。登録の割合は実績の人口あたり年間利用回数に合わせた（PLAN 10章）"


def one(scenario: str, seed: int, share: float, nv: int | None = None) -> dict:
    from . import health as H
    from .params import load_params
    from .simulate import MODE, MODES, _drt_summary, _private_and_local, build_world, drt_users, simulate

    path = OUT / "runs" / f"{scenario}_{seed}_{share:.3f}_{'auto' if nv is None else nv}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ps = load_params(overrides={"drt_register_share": share})
    world = build_world(ps, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = simulate(ps, "S0", seed, world)
        t0 = time.perf_counter()
        res = simulate(ps, scenario, seed, world, nv)
        sec = time.perf_counter() - t0
    pop = world.pop
    o0, o = r0.outings, res.outings
    days = o.success.shape[1]
    yr = 365.0 / days
    wb = H.mean_bus_walk_steps(o0.success, o0.mode, o0.walk_m, pop.walk_speed, float(ps.get("steps_per_min")),
                               MODE["bus"])
    s0 = H.steps_from_params(ps, o0, pop, MODES, wb).mean(axis=1)
    s = H.steps_from_params(ps, o, pop, MODES, wb).mean(axis=1)
    n0, n = H.outing_days(o0.success), H.outing_days(o.success)
    _, public = _private_and_local(world)
    user = drt_users(world, scenario, public).any(axis=1) & pop.can_book     # 登録して予約できる対象者
    ok = (o.mode == MODE["drt"]) | (o.mode == MODE["bus+drt"])
    d = _drt_summary(res, world)
    esc, bec = H.escaped_and_became(n0, n)
    rides_yr = float(ok.sum()) * 2 * yr                                     # 片道の回数
    row = {"シナリオ": scenario, "master_seed": seed, "登録の割合": share, "台数の決め方": "auto" if nv is None else "指定",
           "台数": res.info.get("n_vehicles"),
           "登録して予約できる対象者（人）": int(user.sum()),
           "成立（往復/日）": d["成立（往復/日）"], "成立率": d["成立率（予約できる人）"],
           "年間利用回数（片道）": rides_yr,
           "人口あたり年間利用回数": rides_yr / float(ps.get("population_total")),
           "1台あたり利用（片道/日）": float(ok.sum()) * 2 / days / max(1, res.info.get("n_vehicles") or 1),
           "総走行距離（km/日）": d.get("総走行距離（km/日）", 0.0),
           "週あたり外出日数の変化（高齢者全体）": float(H.weekly_outings(n - n0, days).mean()),
           "週あたり外出日数の変化（登録者）": float(H.weekly_outings(n - n0, days)[user].mean()) if user.any() else 0.0,
           "外出日数の増加（町全体、日/年）": float((n - n0).sum() * yr),
           "閉じこもりの割合の変化（ポイント）": float(H.closed_in(n).mean() - H.closed_in(n0).mean()) * 100,
           "閉じこもりから抜け出した人数": int(esc.sum()), "閉じこもりになった人数": int(bec.sum()),
           "計算時間（秒）": sec}
    for kind, c in H.coefficients(ps):
        v = float(H.yearly_saving(s, s0, c).sum())
        row[f"医療費抑制額（万円/年、{kind}{c}）"] = v / 1e4
        row[f"利用1回あたり抑制額（円、{kind}{c}）"] = v / rides_yr if rides_yr > 0 else np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def summarize(df: pd.DataFrame, keys=("シナリオ", "登録の割合", "台数の決め方", "台数")) -> pd.DataFrame:
    g = df.groupby(list(keys))
    m = g.mean(numeric_only=True).drop(columns=["master_seed"])
    lo = g.quantile(0.025, numeric_only=True).drop(columns=["master_seed"]).add_suffix("_lo")
    hi = g.quantile(0.975, numeric_only=True).drop(columns=["master_seed"]).add_suffix("_hi")
    m["回数"] = g.size()
    return pd.concat([m, lo, hi], axis=1)


def run(seeds: str = "1-30", jobs: int = 4, shares: list[float] | None = None) -> None:
    """登録の割合 × 台数（auto と 1〜8台）× S2・S3 × 町を回し、まとめを書く。止めても続きから。"""
    from joblib import Parallel, delayed
    lo, hi = (int(x) for x in seeds.split("-"))
    shares = shares or SHARES
    todo = [(sc, s, p, nv) for p in sorted(shares, reverse=True) for nv in [None] + VEHICLES[::-1]
            for sc in ("S3", "S2") for s in range(lo, hi + 1)]
    print(f"{len(todo)} 件（並列 {jobs}）", flush=True)
    rows = []
    for r in Parallel(n_jobs=jobs, return_as="generator_unordered")(delayed(one)(*t) for t in todo):
        rows.append(r)
        if len(rows) % 100 and len(rows) != len(todo):
            continue
        print(f"[{len(rows)}/{len(todo)}] {r['シナリオ']} seed {r['master_seed']:2d} 登録 {r['登録の割合']:.2f}："
              f"{r['台数']}台、成立率 {r['成立率']:.3f}、抑制額 {r['医療費抑制額（万円/年、基本0.065）']:.0f}万円、"
              f"{r['計算時間（秒）']:.0f}秒", flush=True)
    df = pd.DataFrame(rows).sort_values(["シナリオ", "登録の割合", "台数の決め方", "台数", "master_seed"])
    df.to_csv(OUT / "runs.csv", index=False, encoding="utf-8-sig")
    sm = summarize(df)
    sm.to_csv(OUT / "by_vehicles.csv", encoding="utf-8-sig")
    # 現実的な台数：成立率（平均）が TARGET_SUCCESS 以上になる最も少ない台数
    pick = []
    for (sc, p), g in sm.xs("指定", level="台数の決め方").groupby(level=["シナリオ", "登録の割合"]):
        okv = g[g["成立率"] >= TARGET_SUCCESS]
        pick.append(okv.iloc[[0]] if len(okv) else g.iloc[[-1]])
    sm = pd.concat(pick).reset_index(level="台数")
    sm.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    keep = ["台数", "登録して予約できる対象者（人）", "成立率", "人口あたり年間利用回数", "1台あたり利用（片道/日）",
            "週あたり外出日数の変化（登録者）", "外出日数の増加（町全体、日/年）", "閉じこもりから抜け出した人数",
            "医療費抑制額（万円/年、基本0.065）", "利用1回あたり抑制額（円、基本0.065）"]
    (OUT / "summary.md").write_text("# 現実的な規模のシナリオ（登録の割合別、成立率 90% 以上の最も少ない台数、30の町の平均）\n\n"
                                    + "```\n" + sm[keep].round(3).to_string() + "\n```\n", encoding="utf-8")
    print(sm[keep].round(3).to_string())



# ---- 図
def registered_s0(share: float) -> float:
    """登録して予約できる対象者の、S0 の週あたり外出日数（30町の平均）。outputs/realistic/registered_s0.json に控える。"""
    from . import health as H
    from .params import load_params
    from .simulate import _private_and_local, build_world, drt_users, simulate
    cache = OUT / "registered_s0.json"
    got = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    key = f"{share:.3f}"
    if key in got:
        return float(got[key])
    ps = load_params(overrides={"drt_register_share": share})
    vals = []
    for s in SEEDS:
        w = build_world(ps, s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            o0 = simulate(ps, "S0", s, w).outings
        _, public = _private_and_local(w)
        user = drt_users(w, "S3", public).any(axis=1) & w.pop.can_book
        vals.append(float(H.weekly_outings(H.outing_days(o0.success), o0.success.shape[1])[user].mean()))
    got[key] = float(np.mean(vals))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    return got[key]


FIG_KEYS = ["fig12_realistic_fleet", "fig13_realistic_scale", "fig14_realistic_users", "fig15_realistic_benchmark"]
BENCH = [("紫波町 しわまる号", 27864 / 32313, "令和7年度"), ("島原市 たしろ号", 2944 * 12 / 42044, "令和3年10月を年に換算"),
         ("筑前町 チョイソコ", 880 * 12 / 30441, "令和5年度後半を年に換算・無料")]
BENCH_SRC = "出典：紫波町長講演資料（2026）、島原市報道資料（R3.11.1）、筑前町地域公共交通会議資料（R6第1回）。人口は各市町村・国交省・福岡県の公表値"


def ready() -> bool:
    return (OUT / "by_vehicles.csv").exists()


def load() -> pd.DataFrame:
    return pd.read_csv(OUT / "by_vehicles.csv", encoding="utf-8-sig")


def _pick(bv: pd.DataFrame, sc: str, p: float, nv: int) -> pd.Series:
    return bv[(bv["シナリオ"] == sc) & (bv["台数の決め方"] == "指定") & np.isclose(bv["登録の割合"], p)
              & (bv["台数"] == nv)].iloc[0]


def upper_bound() -> dict:
    """上限（基本実験、潜在需要にすべて応える）の S3・S2 の平均。"""
    rs = pd.read_csv(MAIN / "run_summary.csv", encoding="utf-8-sig")
    out = {}
    for sc in ("S2", "S3"):
        b = rs[(rs["実験"] == "base") & (rs["シナリオ"] == sc)]
        out[sc] = {"台数": int(b["台数"].iloc[0]), "年間利用回数（片道）": float(b["DRT成立（往復/日）"].mean()) * 2 * 365,
                   "医療費抑制額（万円/年）": float(b["医療費抑制額_0.065_計"].mean()) / 1e4, "成立率": float(b["成立率"].mean())}
    out["S0の週あたり外出日数（高齢者全体）"] = float(rs[(rs["実験"] == "base") & (rs["シナリオ"] == "S0")]["週あたり外出日数"].mean())
    return out


def draw(key: str, size: str | None = None):
    """図12〜15 を1枚描く（matplotlib の図を返す）。size を省くと図ごとの基本の大きさ。"""
    from . import figures as F
    bv = load()
    if key == "fig12_realistic_fleet":
        return F.fig_realistic_fleet(bv, vehicles=tuple(SHOW_VEHICLES), size=size or "slide_full",
                                     caption=COND + "。帯は30町の 2.5〜97.5% 点")
    if key == "fig13_realistic_scale":
        pts = bv[(bv["シナリオ"] == "S3") & (bv["台数の決め方"] == "指定") & bv["台数"].isin(SHOW_VEHICLES)]
        u = upper_bound()["S3"]
        return F.fig_realistic_scale(pts, (u["年間利用回数（片道）"], u["医療費抑制額（万円/年）"]), size=size or "slide_full",
                                     caption=COND + "。点は登録 1〜5% × 2〜5台の組ごとの平均。上限は基本実験（32台、30町）")
    if key == "fig14_realistic_users":
        c = "週あたり外出日数の変化（登録者）"
        rows = []
        for lv, nv in (("shiwa", 5), ("shiwa", 2), ("chikuzen", 3), ("chikuzen", 2)):
            name, p = LEVELS[lv]
            r, s0 = _pick(bv, "S3", p, nv), registered_s0(p)
            rows.append((f"{name.split('の利用')[0]}・{nv}台", s0, s0 + r[c], s0 + r[c + "_lo"], s0 + r[c + "_hi"]))
        n4 = _pick(bv, "S3", 0.04, 5)["登録して予約できる対象者（人）"]
        n15 = _pick(bv, "S3", 0.015, 3)["登録して予約できる対象者（人）"]
        return F.fig_realistic_users(rows, upper_bound()["S0の週あたり外出日数（高齢者全体）"], size=size or "slide_half",
                                     caption=COND + f"\n登録者＝枝道を歩けず DRT に登録して予約できる人（紫波町並み 約{n4:.0f}人、"
                                             f"筑前町並み 約{n15:.0f}人）。橙の線は30町の 2.5〜97.5% 点")
    if key == "fig15_realistic_benchmark":
        model = [("モデル 登録4%・5台", float(_pick(bv, "S3", 0.04, 5)["人口あたり年間利用回数"])),
                 ("モデル 登録1.5%・3台", float(_pick(bv, "S3", 0.015, 3)["人口あたり年間利用回数"]))]
        return F.fig_realistic_benchmark(BENCH, model, size=size or "slide_half", caption=BENCH_SRC)
    raise ValueError("この図はありません")


def write_figures() -> Path:
    from . import figures as F
    figs = OUT / "figures"
    for k in FIG_KEYS:
        F.save(draw(k), figs / k)
    print("図12〜15 を書きました：", figs, flush=True)
    return figs


def _f(x) -> float | None:
    """JSON に入れられる数（nan・なしは None）。"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


def app_data() -> dict:
    """画面の「結果」タブ（現実的な規模）に出す値。シナリオ × 水準 × 台数（2〜5台）。"""
    if not ready():
        return {"ready": False}
    bv = load()
    cols = ["台数", "登録して予約できる対象者（人）", "成立率", "人口あたり年間利用回数", "年間利用回数（片道）",
            "1台あたり利用（片道/日）", "総走行距離（km/日）", "週あたり外出日数の変化（登録者）",
            "外出日数の増加（町全体、日/年）", "閉じこもりの割合の変化（ポイント）", "閉じこもりから抜け出した人数"]
    cols += [c for c in bv.columns if c.startswith(("医療費抑制額（万円/年、", "利用1回あたり抑制額（円、")) and not c.endswith(("_lo", "_hi"))]
    data = {}
    for sc in ("S3", "S2"):
        for lv, (name, p) in LEVELS.items():
            rows = []
            for nv in SHOW_VEHICLES:
                r = _pick(bv, sc, p, nv)
                rows.append({c: {"mean": _f(r[c]), "lo": _f(r.get(c + "_lo")), "hi": _f(r.get(c + "_hi")),
                                 "n": int(r["回数"])} for c in cols})
            data[f"{sc}_{lv}"] = {"rows": rows, "s0_registered": registered_s0(p)}
    lv = {k: v[0] for k, v in LEVELS.items()}
    bench = [{"name": n, "value": v, "note": t} for n, v, t in BENCH]
    return {"ready": True, "data": data, "levels": lv, "vehicles": SHOW_VEHICLES, "upper": upper_bound(),
            "bench": bench, "bench_src": BENCH_SRC}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m drtsim.realistic", description="現実的な規模のシナリオ（PLAN 10章）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="計算（止めても続きから）と図")
    r.add_argument("--seeds", default="1-30")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--shares", default=",".join(str(x) for x in SHARES))
    sub.add_parser("figures", help="図12〜15 だけ作り直す")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.seeds, a.jobs, [float(x) for x in a.shares.split(",")])
    write_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
