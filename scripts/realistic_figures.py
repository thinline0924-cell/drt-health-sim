"""現実的な規模のシナリオの図（図12〜15、PLAN 10章）。scripts/realistic.py の結果から作る。

    uv run python scripts/realistic_figures.py

outputs/realistic/figures/ に PNG（300dpi）・PDF・SVG を書く。
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from drtsim import figures as F
from drtsim import health as H
from drtsim.params import load_params
from drtsim.simulate import _private_and_local, build_world, drt_users, simulate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "realistic"
MAIN = ROOT / "outputs" / "20261217_021732_experiment"
SEEDS = range(1, 31)
COND = "S3 補完型、master_seed 1〜30（30町）、係数0.065円/歩・日。登録の割合は実績の人口あたり年間利用回数に合わせた（PLAN 10章）"


def registered_s0(share: float) -> float:
    """登録して予約できる対象者の、S0 の週あたり外出日数（30町の平均）。"""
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
    return float(np.mean(vals))


def main() -> None:
    bv = pd.read_csv(OUT / "by_vehicles.csv")
    figs = OUT / "figures"
    F.save(F.fig_realistic_fleet(bv, caption=COND + "。帯は30町の 2.5〜97.5% 点"), figs / "fig12_realistic_fleet")

    pts = bv[(bv["シナリオ"] == "S3") & (bv["台数の決め方"] == "指定") & bv["台数"].between(2, 5)]
    rs = pd.read_csv(MAIN / "run_summary.csv")
    b = rs[(rs["実験"] == "base") & (rs["シナリオ"] == "S3")]
    upper = (float(b["DRT成立（往復/日）"].mean()) * 2 * 365, float(b["医療費抑制額_0.065_計"].mean()) / 1e4)
    F.save(F.fig_realistic_scale(pts, upper, caption=COND + "。点は登録 1〜5% × 2〜5台の組ごとの平均。上限は基本実験（32台、30町）"),
           figs / "fig13_realistic_scale")

    def row(name, p, nv):
        r = bv[(bv["シナリオ"] == "S3") & (bv["台数の決め方"] == "指定") & np.isclose(bv["登録の割合"], p)
               & (bv["台数"] == nv)].iloc[0]
        c = "週あたり外出日数の変化（登録者）"
        s0 = base[p]
        return (name, s0, s0 + r[c], s0 + r[c + "_lo"], s0 + r[c + "_hi"])

    base = {p: registered_s0(p) for p in (0.04, 0.015)}
    print("登録者の S0 の週あたり外出日数", base)
    rows = [row("紫波町並み・5台", 0.04, 5), row("紫波町並み・2台", 0.04, 2),
            row("筑前町並み・3台", 0.015, 3), row("筑前町並み・2台", 0.015, 2)]
    all_mean = float(rs[(rs["実験"] == "base") & (rs["シナリオ"] == "S0")]["週あたり外出日数"].mean())
    F.save(F.fig_realistic_users(rows, all_mean, caption=COND + "\n登録者＝枝道を歩けず DRT に登録して予約できる人（紫波町並み 約32人、筑前町並み 約13人）。橙の線は30町の 2.5〜97.5% 点"),
           figs / "fig14_realistic_users")

    s3 = bv[(bv["シナリオ"] == "S3") & (bv["台数の決め方"] == "指定")]
    m4 = float(s3[np.isclose(s3["登録の割合"], 0.04) & (s3["台数"] == 5)]["人口あたり年間利用回数"].iloc[0])
    m15 = float(s3[np.isclose(s3["登録の割合"], 0.015) & (s3["台数"] == 3)]["人口あたり年間利用回数"].iloc[0])
    cases = [("紫波町 しわまる号", 27864 / 32313, "令和7年度"), ("島原市 たしろ号", 2944 * 12 / 42044, "令和3年10月を年に換算"),
             ("筑前町 チョイソコ", 880 * 12 / 30441, "令和5年度後半を年に換算・無料")]
    model = [("モデル 登録4%・5台", m4), ("モデル 登録1.5%・3台", m15)]
    F.save(F.fig_realistic_benchmark(cases, model, caption="出典：紫波町長講演資料（2026）、島原市報道資料（R3.11.1）、筑前町地域公共交通会議資料（R6第1回）。人口は各市町村・国交省・福岡県の公表値"),
           figs / "fig15_realistic_benchmark")
    print("書いた：", figs)


if __name__ == "__main__":
    main()
