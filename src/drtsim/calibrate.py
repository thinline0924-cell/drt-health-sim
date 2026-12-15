"""M7 S0 のキャリブレーション（SPEC 10.2節）。

外出しやすさ θ（確率 π0 で外出しない層 U(0, theta_low_max)、それ以外は Beta(μκ, (1−μ)κ)）の π0・μ・κ を、S0 の外出頻度の4区分が藤田ら（2004）に合うように決める。
各候補は master_seed 1〜5 の平均で評価し、4区分の割合の二乗誤差の和を最小にする。

速い計算：S0 で中心部への外出が成立するかは、車・家族の送迎・枝道だけで決まり θ によらない（SPEC 12.3節）。
そのため「外出したい日に成立するか」を一度だけ求め、θ を作り直して外出日数を数える。
同じ乱数を使うので、実際の S0 の実行と外出日数が一致する（テストで確かめる）。

使い方：uv run python -m drtsim.calibrate configs/experiments/calibrate.yaml
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import optimize, special

from . import figures as F
from . import health as H
from . import simulate as S
from .params import Params, load_params, write_back_values
from .population import theta_uniforms

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Prepared:
    seed: int
    n: int
    u_layer: np.ndarray        # 外出しない層かを決める一様乱数
    u_theta: np.ndarray        # θ の値を決める一様乱数
    low_max: float             # 外出しない層の θ の上限（固定。SPEC 17.9節）
    u_want: np.ndarray         # 外出したいかを決める一様乱数（住民, 日）
    ok_if_want: np.ndarray     # 外出したい日に S0 で成立するか（住民, 日）

    def _count(self, th: np.ndarray) -> np.ndarray:
        return ((self.u_want < th[:, None]) & self.ok_if_want).sum(axis=1)

    def beta_days(self, mu: float, kappa: float) -> np.ndarray:
        """全員がベータ分布の層だとしたときの外出日数。"""
        a, b = mu * kappa, (1.0 - mu) * kappa
        return self._count(np.clip(special.betaincinv(a, b, self.u_theta), 1e-9, 1 - 1e-9))

    def low_days(self) -> np.ndarray:
        """全員が外出しない層だとしたときの外出日数（μ・κ によらない）。"""
        if not hasattr(self, "_low"):
            self._low = self._count(np.clip(self.u_theta * self.low_max, 1e-9, 1 - 1e-9))
        return self._low

    def days_out(self, pi0: float, mu: float, kappa: float) -> np.ndarray:
        return np.where(self.u_layer < pi0, self.low_days(), self.beta_days(mu, kappa))


def prepare(ps: Params, seed: int) -> Prepared:
    world = S.build_world(ps, seed)
    d, pop = world.desires, world.pop
    bus = S.bus_result(world)
    ok_center = (pop.car == 0)[:, None] | d.family_ok | (bus.reason == 0)[:, None]
    ok_if_want = ~d.center | ok_center
    u_layer, u_theta = theta_uniforms(seed, pop.n)
    return Prepared(seed, pop.n, u_layer, u_theta, float(ps.get("theta_low_max")), d.u_want, ok_if_want)


def sse(shares: dict[str, float], target: dict[str, float]) -> float:
    return float(sum((shares[k] - target[k]) ** 2 for k in H.BIN_ORDER))


def _mean(per: list[dict[str, float]]) -> dict[str, float]:
    return {k: float(np.mean([s[k] for s in per])) for k in H.BIN_ORDER}


def mean_shares(preps: list[Prepared], pi0: float, mu: float, kappa: float, th: dict[str, int]) -> dict[str, float]:
    return _mean([H.frequency_shares(p.days_out(pi0, mu, kappa), th) for p in preps])


@dataclass
class Best:
    pi0: float
    mu: float
    kappa: float
    err: float
    shares: dict[str, float]


def search(preps: list[Prepared], target: dict[str, float], th: dict[str, int], pi0_bounds: list[float],
           mu_bounds: list[float], kappa_bounds: list[float], coarse: tuple[int, int, int] = (21, 36, 24)) -> Best:
    """π0・μ・κ の格子で探し、最良の点の近くを Nelder–Mead で詰める（SPEC 10.2節）。"""
    def inside(pi0: float, mu: float, kappa: float) -> bool:
        return (pi0_bounds[0] <= pi0 <= pi0_bounds[1] and mu_bounds[0] <= mu <= mu_bounds[1]
                and kappa_bounds[0] <= kappa <= kappa_bounds[1])

    def f(pi0: float, mu: float, kappa: float) -> float:
        return sse(mean_shares(preps, pi0, mu, kappa, th), target) if inside(pi0, mu, kappa) else 1e9

    pis = np.linspace(pi0_bounds[0], pi0_bounds[1], coarse[0])
    mus = np.linspace(mu_bounds[0], mu_bounds[1], coarse[1])
    kappas = np.geomspace(kappa_bounds[0], kappa_bounds[1], coarse[2])
    best = (np.inf, 0.0, 0.0, 0.0)
    for mu in mus:
        for kappa in kappas:
            beta = [p.beta_days(mu, kappa) for p in preps]     # π0 によらないので一度だけ数える
            for pi0 in pis:
                per = [H.frequency_shares(np.where(p.u_layer < pi0, p.low_days(), b), th) for p, b in zip(preps, beta)]
                e = sse(_mean(per), target)
                if e < best[0]:
                    best = (e, pi0, mu, kappa)
    x0 = np.array([best[1], best[2], np.log(best[3])])
    r = optimize.minimize(lambda x: f(x[0], x[1], float(np.exp(x[2]))), x0, method="Nelder-Mead",
                          options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 600,
                                   "initial_simplex": [x0, x0 + [0.01, 0, 0], x0 + [0, 0.01, 0], x0 + [0, 0, 0.1]]})
    cands = [best, (float(r.fun), r.x[0], r.x[1], float(np.exp(r.x[2])))]
    err, pi0, mu, kappa = min(cands, key=lambda c: c[0])
    return Best(float(pi0), float(mu), float(kappa), float(err), mean_shares(preps, pi0, mu, kappa, th))


def verify(ps: Params, seeds: list[int]) -> pd.DataFrame:
    """採用した値で実際に S0 を回し、各 seed の4区分と1日あたりの外出率を出す。"""
    th = ps.get("bin_thresholds_days_in_28")
    rows = []
    for s in seeds:
        res = S.simulate(ps, "S0", s)
        n = H.outing_days(res.outings.success)
        rows.append({"seed": s, **H.frequency_shares(n, th),
                     "closed_in": float(H.closed_in(n).mean()),
                     "daily_outing_rate": float(res.outings.success.mean())})
    return pd.DataFrame(rows)


def calibrate(ps: Params, seeds: list[int], coarse: tuple[int, int, int] = (21, 36, 24)) -> tuple[Best, pd.DataFrame]:
    preps = [prepare(ps, s) for s in seeds]
    best = search(preps, ps.get("target_outing_freq"), ps.get("bin_thresholds_days_in_28"),
                  ps.get("theta_low_share_bounds"), ps.get("theta_mean_bounds"), ps.get("theta_conc_bounds"), coarse)
    ps_best = ps.with_overrides({"theta_low_share": best.pi0, "theta_mean": best.mu, "theta_conc": best.kappa})
    return best, verify(ps_best, seeds)


def calibration_table(best: Best, per_seed: pd.DataFrame, target: dict[str, float], tol_pt: float) -> pd.DataFrame:
    rows = []
    for k in H.BIN_ORDER:
        rep = float(per_seed[k].mean())
        rows.append({"区分": H.BIN_LABELS[k], "key": k, "目標": target[k], "再現値": rep,
                     "最小": float(per_seed[k].min()), "最大": float(per_seed[k].max()),
                     "差（ポイント）": (rep - target[k]) * 100, "合格": abs(rep - target[k]) * 100 <= tol_pt})
    t = pd.DataFrame(rows)
    t.attrs.update({"pi0": best.pi0, "mu": best.mu, "kappa": best.kappa, "err": best.err})
    return t


def fig_calibration(table: pd.DataFrame, *, size: str = "paper", caption: str = ""):
    """図2：外出頻度4区分の目標と S0 の再現値。"""
    fig, ax = F.new_figure(size)
    x = np.arange(len(table))
    w = 0.36
    fs = F.plt.rcParams["font.size"]
    ax.bar(x - w / 2 - 0.01, table["目標"] * 100, w, color="white", edgecolor=F.INK_2, linewidth=1.0,
           hatch="////", label="目標（藤田ら 2004）")
    yerr = np.vstack([(table["再現値"] - table["最小"]) * 100, (table["最大"] - table["再現値"]) * 100])
    ax.bar(x + w / 2 + 0.01, table["再現値"] * 100, w, color=F.SCENARIO_COLORS["S0"], edgecolor="none",
           label="S0 の再現値（5回の平均、線は最小〜最大）")
    ax.errorbar(x + w / 2 + 0.01, table["再現値"] * 100, yerr=yerr, fmt="none", ecolor=F.INK, elinewidth=0.9, capsize=0)
    for xi, (t, r) in enumerate(zip(table["目標"], table["再現値"])):
        ax.text(xi - w / 2, t * 100 + 1.2, f"{t * 100:.1f}", ha="center", va="bottom", fontsize=fs * 0.82, color=F.INK_2)
        ax.text(xi + w / 2, r * 100 + 1.2, f"{r * 100:.1f}", ha="center", va="bottom", fontsize=fs * 0.82, color=F.INK)
    ax.set_xticks(x, [f"{lab}\n（28日で{rng}）" for lab, rng in zip(table["区分"], ["22日以上", "8〜21日", "4〜7日", "3日以下"])])
    ax.set_ylabel("65歳以上に占める割合（%）")
    ax.set_ylim(0, max(100, float(table[["目標", "再現値"]].max().max() * 100 + 10)))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("図2　外出頻度の分布：目標と現状（S0）の再現値")
    if caption:
        F.note(ax, caption)
    return fig


def run_config(config_path: Path) -> list[Path]:
    from .report import new_output_dir
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seeds = cfg.get("seeds") or list(range(1, 6))
    outs = []
    for run in cfg["runs"]:
        ps = load_params(overrides=run.get("overrides") or {})
        out = new_output_dir(f"{cfg.get('name', 'calibrate')}_{run['label']}", ps)
        best, per_seed = calibrate(ps, seeds, tuple(cfg.get("coarse_grid", (21, 36, 24))))
        table = calibration_table(best, per_seed, ps.get("target_outing_freq"), ps.get("tolerance_pt"))
        table.insert(0, "theta_conc", best.kappa)
        table.insert(0, "theta_mean", best.mu)
        table.insert(0, "theta_low_share", best.pi0)
        table.to_csv(out / "calibration.csv", index=False, encoding="utf-8-sig")
        per_seed.to_csv(out / "calibration_per_seed.csv", index=False, encoding="utf-8-sig")
        cap = (f"master_seed={seeds[0]}〜{seeds[-1]}、θ：確率π0で U(0,{ps.get('theta_low_max')})、それ以外 Beta(μκ,(1−μ)κ)。"
               f"π0={best.pi0:.4f}、μ={best.mu:.4f}、κ={best.kappa:.4f}、上書き：{run.get('overrides') or 'なし'}")
        F.save(fig_calibration(table, caption=cap), out / "fig2_calibration")
        if run.get("write_back"):
            write_back_values({"theta_low_share": round(best.pi0, 4), "theta_mean": round(best.mu, 4),
                               "theta_conc": round(best.kappa, 4)})
        ok = bool(table["合格"].all())
        print(f"\n== キャリブレーション {run['label']}（seed {seeds}、上書き：{run.get('overrides') or 'なし'}）")
        print(f"π0 = {best.pi0:.4f}, μ = {best.mu:.4f}, κ = {best.kappa:.4f}, 二乗誤差の和 = {best.err:.6f}")
        print(table.drop(columns=["theta_low_share", "theta_mean", "theta_conc", "key"]).round(4).to_string(index=False))
        print(f"V4：{'合格（各区分の差が3ポイント以内）' if ok else '不合格'}")
        print(f"1日あたりの外出率（S0）：{per_seed['daily_outing_rate'].mean():.3f}（国交省 2017 の人口密度の低い都市 約0.60 と並べて示す）")
        print(f"閉じこもりの割合（S0）：{per_seed['closed_in'].mean():.4f}")
        if run.get("write_back"):
            print("params.yaml の theta_low_share・theta_mean・theta_conc に書き戻しました")
        print(f"出力：{out}")
        outs.append(out)
    return outs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default=str(ROOT / "configs" / "experiments" / "calibrate.yaml"))
    args = ap.parse_args(argv)
    run_config(Path(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
