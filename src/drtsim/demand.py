"""M3 外出の希望（SPEC 7章）。

住民 i の日 d の希望を、demand の種から作る。シナリオを受け取らないので、どのシナリオでも同じ列になる。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .params import Params
from .population import FAMILY, Population
from .rng import stream


@dataclass
class Desires:
    want: np.ndarray        # (住民, 日) 外出したいか
    center: np.ndarray      # (住民, 日) 行き先が中心部か（偽なら集落内）
    t_dep: np.ndarray       # (住民, 日) 中心部への出発希望時刻（分）
    dwell: float            # 中心部での滞在時間（分）
    family_ok: np.ndarray   # (住民, 日) 家族の送迎が使えるか
    u_want: np.ndarray      # (住民, 日) 外出したいかを決めた一様乱数（キャリブレーションで使う）

    @property
    def n_days(self) -> int:
        return self.want.shape[1]

    def to_frame(self) -> pd.DataFrame:
        n, d = self.want.shape
        return pd.DataFrame({
            "agent_id": np.repeat(np.arange(n), d),
            "day": np.tile(np.arange(d), n),
            "want": self.want.ravel(),
            "dest": np.where(self.center.ravel(), "center", "local"),
            "t_dep": self.t_dep.ravel(),
            "dwell": self.dwell,
            "family_ok": self.family_ok.ravel(),
        })


def uniforms(master_seed: int, label: str, shape: tuple[int, int]) -> np.ndarray:
    return stream(master_seed, "demand", label).random(shape)


def build_desires(ps: Params, pop: Population, master_seed: int, theta: np.ndarray | None = None) -> Desires:
    """theta を渡すと、その θ で「外出したいか」を作る（キャリブレーション用）。乱数は同じ。"""
    n, days = pop.n, int(ps.get("n_days"))
    shape = (n, days)
    th = pop.theta if theta is None else theta
    u_want = uniforms(master_seed, "want", shape)
    want = u_want < th[:, None]
    center = uniforms(master_seed, "dest", shape) < ps.get("p_center")
    t0, t1 = ps.get("dep_time_min"), ps.get("dep_time_max")
    t_dep = t0 + uniforms(master_seed, "t_dep", shape) * (t1 - t0)
    family_ok = (pop.car == FAMILY)[:, None] & (uniforms(master_seed, "family", shape) < ps.get("q_family"))
    return Desires(want, center, t_dep, float(ps.get("dwell_min")), family_ok, u_want)
