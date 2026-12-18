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

# 登録の割合 r × 行きたい日に使う確率 u（12/18 監査 C3）。u は会員1人あたりの年間利用回数（島原市 約31回）に合わせる
USE = 0.085
SHARES = [0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
OLD = [(0.015, 1.0), (0.04, 1.0)]         # 12/18 前半の合わせ方（登録者がほぼ毎日使う）。比べるために残す
VEHICLES = list(range(1, 9))
TARGET_SUCCESS = 0.90
SHOW_VEHICLES = [2, 3, 4, 5]
SEEDS = range(1, 31)
STEP_VARIANTS = {"7000": None, "4000": 4000.0, "3000": 3000.0}      # DRT の対象者の外出日の歩数（監査 C1）
BETA = 0.7      # 実績の利用のうち高齢者の分（筑前町：利用者の7割以上が60歳以上）。合わせる目標に掛ける（監査 C2）
PER_MEMBER = 2944 * 12 / 1127      # 島原市：会員1人あたりの年間利用（片道）＝ 約31.3回
BENCH_PER_CAPITA = {"shiwa": 27864 / 32313, "chikuzen": 880 * 12 / 30441}
COND = ("S3 補完型、master_seed 1〜30（30町）、係数0.065円/歩・日。登録の割合と利用の確率は、実績の人口あたり年間利用（高齢者の分 7割）"
        "と会員1人あたり年間利用（約31回）に合わせた（PLAN 12章）")


def _fp() -> str:
    """計算に効く設定とコードの指紋。キャッシュの置き場所に使い、古い結果を使い回さない（監査 F3）。"""
    import hashlib
    from . import numba_source_hash
    from .experiment import params_fingerprint
    src = "".join((ROOT / "src" / "drtsim" / f).read_text(encoding="utf-8") for f in
                  ("simulate.py", "combined.py", "health.py", "population.py", "demand.py", "fixed_route.py",
                   "drt/requests.py", "realistic.py"))
    h = hashlib.sha1((params_fingerprint() + numba_source_hash() + src.split("# ---- 図")[0]).encode("utf-8"))
    return h.hexdigest()[:10]


def _key(share: float, use: float, extra: dict | None) -> str:
    ex = "" if not extra else "_" + "_".join(f"{k}-{v}" for k, v in sorted(extra.items())).replace(":", "")
    return f"r{share:.3f}_u{use:.3f}{ex}"


def one(scenario: str, seed: int, share: float, use: float = 1.0, nv: int | None = None,
        extra: dict | None = None, fp: str | None = None) -> dict:
    from . import health as H
    from .params import load_params
    from .simulate import MODE, MODES, _drt_summary, build_world, drt_registered, simulate

    fp = fp or _fp()
    path = OUT / "runs" / fp / f"{scenario}_{seed}_{_key(share, use, extra)}_{'auto' if nv is None else nv}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ov = {"drt_register_share": share, "drt_use_prob": use, **(extra or {})}
    ps = load_params(overrides=ov)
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
    n0, n = H.outing_days(o0.success), H.outing_days(o.success)
    reg = drt_registered(world)                                             # 登録して予約できる人
    ok = (o.mode == MODE["drt"]) | (o.mode == MODE["bus+drt"])
    d = _drt_summary(res, world)
    esc, bec = H.escaped_and_became(n0, n)
    rides_yr = float(ok.sum()) * 2 * yr                                     # 片道の回数
    used = ok.any(axis=1)
    dw = H.weekly_outings(n - n0, days)
    row = {"シナリオ": scenario, "master_seed": seed, "登録の割合": share, "利用の確率": use,
           "条件": json.dumps(extra or {}, ensure_ascii=False, sort_keys=True),
           "台数の決め方": "auto" if nv is None else "指定", "台数": res.info.get("n_vehicles"),
           "登録して予約できる対象者（人）": int(reg.sum()), "期間中に使った人（人）": int(used.sum()),
           "成立（往復/日）": d["成立（往復/日）"], "成立率": d["成立率（予約できる人）"],
           "年間利用回数（片道）": rides_yr,
           "人口あたり年間利用回数": rides_yr / float(ps.get("population_total")),
           "会員1人あたり年間利用回数": rides_yr / max(1, int(reg.sum())),
           "1台あたり利用（片道/日）": float(ok.sum()) * 2 / days / max(1, res.info.get("n_vehicles") or 1),
           "総走行距離（km/日）": d.get("総走行距離（km/日）", 0.0),
           "週あたり外出日数の変化（高齢者全体）": float(dw.mean()),
           "週あたり外出日数の変化（登録者）": float(dw[reg].mean()) if reg.any() else 0.0,
           "週あたり外出日数（登録者、S0）": float(H.weekly_outings(n0, days)[reg].mean()) if reg.any() else 0.0,
           "外出日数の増加（町全体、日/年）": float((n - n0).sum() * yr),
           "閉じこもりの割合の変化（ポイント）": float(H.closed_in(n).mean() - H.closed_in(n0).mean()) * 100,
           "閉じこもりから抜け出した人数": int(esc.sum()), "閉じこもりになった人数": int(bec.sum()),
           "計算時間（秒）": sec}
    for sv, val in STEP_VARIANTS.items():
        s0 = H.steps_from_params(ps, o0, pop, MODES, wb, steps_out_target=val).mean(axis=1)
        s = H.steps_from_params(ps, o, pop, MODES, wb, steps_out_target=val).mean(axis=1)
        for kind, c in H.coefficients(ps):
            v = float(H.yearly_saving(s, s0, c).sum())
            row[f"医療費抑制額（万円/年、{kind}{c}、歩数{sv}）"] = v / 1e4
            row[f"利用1回あたり抑制額（円、{kind}{c}、歩数{sv}）"] = v / rides_yr if rides_yr > 0 else np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


KEYS = ("シナリオ", "登録の割合", "利用の確率", "条件", "台数の決め方", "台数")


def summarize(df: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    g = df.groupby(list(keys))
    m = g.mean(numeric_only=True).drop(columns=["master_seed"])
    lo = g.quantile(0.025, numeric_only=True).drop(columns=["master_seed"]).add_suffix("_lo")
    hi = g.quantile(0.975, numeric_only=True).drop(columns=["master_seed"]).add_suffix("_hi")
    m["回数"] = g.size()
    return pd.concat([m, lo, hi], axis=1)


def plan(seeds=SEEDS, extra_main: list[dict] | None = None) -> list[tuple]:
    """回す組：(シナリオ, seed, r, u, 台数, 条件)。"""
    todo = []
    combos = [(r, USE, None) for r in SHARES] + [(r, u, None) for r, u in OLD]
    for ex in extra_main or []:
        combos += [(r, USE, ex) for r in (0.12, 0.35)]
    for r, u, ex in combos:
        for nv in [None] + VEHICLES[::-1]:
            for sc in ("S3", "S2"):
                for s in seeds:
                    todo.append((sc, s, r, u, nv, ex))
    return todo


EXTRA_MAIN = [{"dep_time_max": "13:00"}]       # 出発の時刻を昼まで広げた感度分析（監査 M5）


def run(seeds: str = "1-30", jobs: int = 4) -> None:
    """登録の割合 × 利用の確率 × 台数（auto と 1〜8台）× S2・S3 × 町を回し、まとめを書く。止めても続きから。"""
    from joblib import Parallel, delayed
    lo, hi = (int(x) for x in seeds.split("-"))
    fp = _fp()
    todo = plan(range(lo, hi + 1), EXTRA_MAIN)
    print(f"{len(todo)} 件（並列 {jobs}、指紋 {fp}）", flush=True)
    rows = []
    for r in Parallel(n_jobs=jobs, return_as="generator_unordered")(
            delayed(one)(sc, s, p, u, nv, ex, fp) for sc, s, p, u, nv, ex in todo):
        rows.append(r)
        if len(rows) % 200 and len(rows) != len(todo):
            continue
        print(f"[{len(rows)}/{len(todo)}] {r['シナリオ']} seed {r['master_seed']:2d} 登録 {r['登録の割合']:.3f}・"
              f"確率 {r['利用の確率']:.2f}：{r['台数']}台、成立率 {r['成立率']:.3f}", flush=True)
    df = pd.DataFrame(rows).sort_values(list(KEYS) + ["master_seed"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "runs.csv", index=False, encoding="utf-8-sig")
    sm = summarize(df)
    sm.to_csv(OUT / "by_vehicles.csv", encoding="utf-8-sig")
    write_levels(sm)


def levels_from(sm: pd.DataFrame) -> dict:
    """実績に合う登録の割合（S3、u=USE、出発は基本、台数5台の人口あたり利用が目標に最も近い r）。"""
    d = sm.reset_index()
    d = d[(d["シナリオ"] == "S3") & np.isclose(d["利用の確率"], USE) & (d["条件"] == "{}")
          & (d["台数の決め方"] == "指定") & (d["台数"] == 5)]
    out = {}
    for lv, bench in BENCH_PER_CAPITA.items():
        for beta in (BETA, 1.0):
            tgt = bench * beta
            i = (d["人口あたり年間利用回数"] - tgt).abs().idxmin()
            out[f"{lv}_b{int(beta * 100)}"] = {"r": float(d.loc[i, "登録の割合"]), "target": tgt, "beta": beta,
                                              "got": float(d.loc[i, "人口あたり年間利用回数"]),
                                              "per_member": float(d.loc[i, "会員1人あたり年間利用回数"])}
    return out


def write_levels(sm: pd.DataFrame) -> None:
    lv = levels_from(sm)
    (OUT / "levels.json").write_text(json.dumps(lv, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(lv, ensure_ascii=False, indent=1))


# ==== 図・表・画面（ここから下はキャッシュの指紋に入れない）
LEVEL_NAMES = {"shiwa": "紫波町並みの利用", "chikuzen": "筑前町並みの利用"}
FIG_KEYS = ["fig12_realistic_fleet", "fig13_realistic_scale", "fig14_realistic_users", "fig15_realistic_benchmark"]
BENCH_SRC = "出典：紫波町長講演資料（2026）、島原市報道資料（R3.11.1）、筑前町地域公共交通会議資料（R6第1回）。人口は各市町村・国交省・福岡県の公表値"


def ready() -> bool:
    return (OUT / "by_vehicles.csv").exists() and (OUT / "levels.json").exists()


def load() -> pd.DataFrame:
    d = pd.read_csv(OUT / "by_vehicles.csv", encoding="utf-8-sig")
    d["条件"] = d["条件"].fillna("{}")
    return d


def levels() -> dict:
    """利用の水準：紫波町並み・筑前町並み（実績 × 高齢者の分 0.7）と、高齢者の分を 1.0 にした上側。"""
    lv = json.loads((OUT / "levels.json").read_text(encoding="utf-8"))
    out = {}
    for k in ("shiwa", "chikuzen"):
        m = lv[f"{k}_b70"]
        out[k] = {"name": LEVEL_NAMES[k], "r": m["r"], "u": USE, "target": m["target"],
                  "label": f"{LEVEL_NAMES[k]}（登録 {m['r'] * 100:.0f}%）"}
    out["shiwa_b100"] = {"name": "紫波町並み（高齢者の分 10割）", "r": lv["shiwa_b100"]["r"], "u": USE,
                         "target": lv["shiwa_b100"]["target"]}
    return out


def _sel(bv: pd.DataFrame, sc: str, r: float, u: float = USE, cond: str = "{}") -> pd.DataFrame:
    return bv[(bv["シナリオ"] == sc) & np.isclose(bv["登録の割合"], r) & np.isclose(bv["利用の確率"], u)
              & (bv["条件"] == cond) & (bv["台数の決め方"] == "指定")].set_index("台数")


def base_vehicles(bv: pd.DataFrame, sc: str, r: float, u: float = USE) -> int:
    """成立率（30町の平均）が TARGET_SUCCESS 以上になる最も少ない台数。"""
    d = _sel(bv, sc, r, u)
    okv = d[d["成立率"] >= TARGET_SUCCESS]
    return int(okv.index.min()) if len(okv) else int(d.index.max())


BASE_STEPS = "3000"      # 主な結果の歩数（12/18 ユーザーの決定。params の steps_out_drt_target と同じ）
STEP_ORDER = ["3000", "4000", "7000"]


def col(kind: str = "基本", c: float = 0.065, sv: str = BASE_STEPS) -> str:
    return f"医療費抑制額（万円/年、{kind}{c}、歩数{sv}）"


def upper_bound() -> dict:
    """上限（基本実験、対象者全員が中心部へ行きたい日に毎回使う）の S3・S2 の平均。歩数は params の基本（3,000歩）。"""
    rs = pd.read_csv(MAIN / "run_summary.csv", encoding="utf-8-sig")
    out = {}
    for sc in ("S2", "S3"):
        b = rs[(rs["実験"] == "base") & (rs["シナリオ"] == sc)]
        out[sc] = {"台数": int(b["台数"].iloc[0]), "年間利用回数（片道）": float(b["DRT成立（往復/日）"].mean()) * 2 * 365,
                   "医療費抑制額（万円/年）": float(b["医療費抑制額_0.065_計"].mean()) / 1e4, "成立率": float(b["成立率"].mean())}
    out["S0の週あたり外出日数（高齢者全体）"] = float(rs[(rs["実験"] == "base") & (rs["シナリオ"] == "S0")]["週あたり外出日数"].mean())
    return out


def sensitivity(bv: pd.DataFrame | None = None, sc: str = "S3") -> pd.DataFrame:
    """現実的な規模の感度分析（紫波町並み・基本の台数）。歩数・係数・新しく生まれた外出の割合 α・高齢者の分 β・
    出発の時刻・登録者の使い方。α は計算のあとで掛ける（DRT の利用のうち、DRT がなければ外出しなかった分）。"""
    bv = load() if bv is None else bv
    lv = levels()
    r = lv["shiwa"]["r"]
    nv = base_vehicles(bv, sc, r)
    base = _sel(bv, sc, r).loc[nv]
    rows = []

    def add(item, label, v, ok=None):
        rows.append({"項目": item, "値": label, "医療費抑制額（万円/年）": float(v),
                     "基本との比": float(v) / float(base[col()]), "成立率": None if ok is None else float(ok)})
    add("基本", f"紫波町並み・{nv}台・外出日3,000歩・係数0.065", base[col()], base["成立率"])
    for sv in ("4000", "7000"):
        add("対象者の外出日の歩数", f"{int(sv):,}歩" + ("（国交省の一般の住民）" if sv == "7000" else ""), base[col(sv=sv)])
    for kind, c in (("基本", 0.072), ("下限", 0.0015), ("下限", 0.0044)):
        add("係数", f"{kind} {c}", base[col(kind, c)])
    add("新しく生まれた外出の割合 α", "0.5（半分は他の手段からの乗り換え）", base[col()] * 0.5)
    rb = lv["shiwa_b100"]["r"]
    d = _sel(bv, sc, rb)
    if nv in d.index:
        add("実績のうち高齢者の分 β", f"1.0（登録 {rb * 100:.0f}%）", d.loc[nv, col()], d.loc[nv, "成立率"])
    d = _sel(bv, sc, r, cond=json.dumps({"dep_time_max": "13:00"}, ensure_ascii=False, sort_keys=True))
    if nv in d.index:
        add("出発の時刻の範囲", "8〜13時", d.loc[nv, col()], d.loc[nv, "成立率"])
    for ro, uo in OLD:
        d = _sel(bv, sc, ro, uo)
        if nv in d.index:
            add("登録者の使い方", f"少数がほぼ毎日（登録 {ro * 100:.1f}%・毎回）", d.loc[nv, col()], d.loc[nv, "成立率"])
    return pd.DataFrame(rows)


def draw(key: str, size: str | None = None):
    """図12〜15 を1枚描く（matplotlib の図を返す）。size を省くと図ごとの基本の大きさ。"""
    from . import figures as F
    bv = load()
    lv = levels()
    if key == "fig12_realistic_fleet":
        panels = []
        for k in ("shiwa", "chikuzen"):
            d = _sel(bv, "S3", lv[k]["r"]).loc[SHOW_VEHICLES]
            series = {sv: (list(d[col(sv=sv)]), list(d[col(sv=sv) + "_lo"]), list(d[col(sv=sv) + "_hi"]))
                      for sv in STEP_ORDER}
            panels.append((f"{lv[k]['name']}（登録 {lv[k]['r'] * 100:.0f}%）", SHOW_VEHICLES, series, list(d["成立率"])))
        return F.fig_realistic_fleet(panels, size=size or "slide_full",
                                     caption=COND + "。線は DRT の対象者の外出日の歩数（基本3,000歩：国交省2017・Davis ほか2011 による）、帯は町による違い（2.5〜97.5%点）")
    if key == "fig13_realistic_scale":
        d = bv[(bv["シナリオ"] == "S3") & np.isclose(bv["利用の確率"], USE) & (bv["条件"] == "{}")
               & (bv["台数の決め方"] == "指定") & bv["台数"].isin(SHOW_VEHICLES)]
        pts = [(r["年間利用回数（片道）"], r[col(sv=sv)], sv) for _, r in d.iterrows() for sv in STEP_ORDER]
        per = {sv: float((d[col(sv=sv)] * 1e4).sum() / d["年間利用回数（片道）"].sum()) for sv in STEP_ORDER}
        u = upper_bound()["S3"]
        return F.fig_realistic_scale(pts, per, (u["年間利用回数（片道）"], u["医療費抑制額（万円/年）"]), size=size or "slide_full",
                                     caption=COND + "。点は登録 8〜45%・2〜5台の組ごとの平均。上限は基本実験（32台、30町）")
    if key == "fig14_realistic_users":
        rows = []
        for k, nv in (("shiwa", base_vehicles(bv, "S3", lv["shiwa"]["r"])), ("shiwa", 2),
                      ("chikuzen", base_vehicles(bv, "S3", lv["chikuzen"]["r"])), ("chikuzen", 2)):
            r = _sel(bv, "S3", lv[k]["r"]).loc[nv]
            s0, c = r["週あたり外出日数（登録者、S0）"], "週あたり外出日数の変化（登録者）"
            rows.append((f"{lv[k]['name'].replace('の利用', '')}・{nv}台", s0, s0 + r[c], s0 + r[c + "_lo"], s0 + r[c + "_hi"]))
        n1 = _sel(bv, "S3", lv["shiwa"]["r"]).iloc[0]["登録して予約できる対象者（人）"]
        n2 = _sel(bv, "S3", lv["chikuzen"]["r"]).iloc[0]["登録して予約できる対象者（人）"]
        return F.fig_realistic_users(rows, upper_bound()["S0の週あたり外出日数（高齢者全体）"], size=size or "slide_half",
                                     caption=COND + f"\n登録者＝枝道を歩けず DRT に登録して予約できる人（紫波町並み 約{n1:.0f}人、"
                                             f"筑前町並み 約{n2:.0f}人）。点は町の平均、線は変化の町による違い（2.5〜97.5%点）を S0 の平均に足したもの")
    if key == "fig15_realistic_benchmark":
        sh = _sel(bv, "S3", lv["shiwa"]["r"]).loc[base_vehicles(bv, "S3", lv["shiwa"]["r"])]
        ch = _sel(bv, "S3", lv["chikuzen"]["r"]).loc[base_vehicles(bv, "S3", lv["chikuzen"]["r"])]
        pc = [("紫波町 しわまる号", BENCH_PER_CAPITA["shiwa"], "令和7年度", False),
              ("島原市 たしろ号", 2944 * 12 / 42044, "令和3年10月を年に換算", False),
              ("筑前町 チョイソコ", BENCH_PER_CAPITA["chikuzen"], "令和5年度後半を年に換算・無料", False),
              ("モデル 紫波町並み", float(sh["人口あたり年間利用回数"]), f"目標 {lv['shiwa']['target']:.2f}（実績×高齢者の分0.7）", True),
              ("モデル 筑前町並み", float(ch["人口あたり年間利用回数"]), f"目標 {lv['chikuzen']['target']:.2f}", True)]
        pm = [("島原市 たしろ号", PER_MEMBER, "利用 2,944人/月 ÷ 会員 1,127人", False),
              ("モデル 紫波町並み", float(sh["会員1人あたり年間利用回数"]), "", True),
              ("モデル 筑前町並み", float(ch["会員1人あたり年間利用回数"]), "", True)]
        return F.fig_realistic_benchmark(pc, pm, size=size or "slide_full", caption=BENCH_SRC)
    raise ValueError("この図はありません")


def write_figures() -> Path:
    from . import figures as F
    figs = OUT / "figures"
    for k in FIG_KEYS:
        F.save(draw(k), figs / k)
    sensitivity().to_csv(OUT / "sensitivity.csv", index=False, encoding="utf-8-sig")
    print("図12〜15 と感度分析の表を書きました：", figs, flush=True)
    return figs


def _f(x) -> float | None:
    """JSON に入れられる数（nan・なしは None）。"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(x) else x


def app_data() -> dict:
    """画面の「結果」タブ（現実的な規模）に出す値。シナリオ × 水準 × 歩数 × 台数（2〜5台）。"""
    if not ready():
        return {"ready": False}
    bv = load()
    lv = levels()
    cols = ["登録して予約できる対象者（人）", "期間中に使った人（人）", "成立率", "人口あたり年間利用回数", "会員1人あたり年間利用回数",
            "年間利用回数（片道）", "1台あたり利用（片道/日）", "総走行距離（km/日）", "週あたり外出日数の変化（登録者）",
            "週あたり外出日数（登録者、S0）", "外出日数の増加（町全体、日/年）", "閉じこもりの割合の変化（ポイント）",
            "閉じこもりから抜け出した人数"]
    data = {}
    for sc in ("S3", "S2"):
        for k in ("shiwa", "chikuzen"):
            d = _sel(bv, sc, lv[k]["r"])
            for sv in STEP_ORDER:
                rows = []
                for nv in SHOW_VEHICLES:
                    r = d.loc[nv]
                    cc = cols + [c for c in r.index if c.startswith(("医療費抑制額（万円/年、", "利用1回あたり抑制額（円、"))
                                 and f"、歩数{sv}）" in c and not c.endswith(("_lo", "_hi"))]
                    rows.append({c.replace(f"、歩数{sv}", ""): {"mean": _f(r[c]), "lo": _f(r.get(c + "_lo")),
                                 "hi": _f(r.get(c + "_hi")), "n": int(r["回数"])} for c in cc})
                data[f"{sc}_{k}_{sv}"] = {"rows": rows, "base_nv": base_vehicles(bv, sc, lv[k]["r"])}
    sens = sensitivity(bv)
    return {"ready": True, "data": data, "levels": {k: lv[k]["label"] for k in ("shiwa", "chikuzen")},
            "vehicles": SHOW_VEHICLES, "steps": STEP_ORDER, "upper": upper_bound(),
            "bench": [{"name": "紫波町 しわまる号", "value": BENCH_PER_CAPITA["shiwa"]},
                      {"name": "島原市 たしろ号", "value": 2944 * 12 / 42044},
                      {"name": "筑前町 チョイソコ", "value": BENCH_PER_CAPITA["chikuzen"]}],
            "per_member": PER_MEMBER, "use": USE, "beta": BETA, "bench_src": BENCH_SRC,
            "sensitivity": [{k: (_f(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r.items()}
                            for r in sens.to_dict("records")]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m drtsim.realistic", description="現実的な規模のシナリオ（PLAN 10・12章）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="計算（止めても続きから）と図")
    r.add_argument("--seeds", default="1-30")
    r.add_argument("--jobs", type=int, default=4)
    sub.add_parser("figures", help="図12〜15 と感度分析の表だけ作り直す")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.seeds, a.jobs)
    write_figures()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
