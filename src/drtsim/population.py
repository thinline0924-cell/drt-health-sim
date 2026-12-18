"""M2 住民と住民像（SPEC 6章）。

個人のデータは使わず、統計から住民一人ひとりを作る。
属性ごとに別の乱数の列を使う（PLAN 3章2）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .params import Params
from .region import Region
from .rng import stream

AGE_KEYS = ["age_65_69", "age_70_74", "age_75_79", "age_80_84", "age_85_plus"]
AGE_LABELS = ["65〜69", "70〜74", "75〜79", "80〜84", "85以上"]
CAR_KEYS = ["self_drive", "family", "none"]
SELF, FAMILY, NONE = 0, 1, 2
PERSONAS = ["A", "B", "C", "D"]
OLD_FROM = 2   # 年齢階級の番号 2（75〜79）以上が後期高齢者


@dataclass
class Population:
    settlement: np.ndarray   # 集落ID
    age_class: np.ndarray    # 0..4
    walk_speed: np.ndarray   # m/分
    max_walk: np.ndarray     # m
    car: np.ndarray          # 0 self_drive / 1 family / 2 none
    can_book: np.ndarray     # bool
    spur: np.ndarray         # m（集落の地点＝停留所までの徒歩距離）
    theta: np.ndarray        # 外出しやすさ
    persona: np.ndarray      # "A" "B" "C" "D"
    registered: np.ndarray | None = None   # bool。S2・S3 の DRT に登録している（None はすべて登録）

    def __post_init__(self) -> None:
        if self.registered is None:
            self.registered = np.ones(len(self.settlement), bool)

    @property
    def n(self) -> int:
        return len(self.settlement)

    @property
    def is_old(self) -> np.ndarray:
        return self.age_class >= OLD_FROM

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "agent_id": np.arange(self.n),
            "settlement": self.settlement,
            "age_class": pd.Categorical.from_codes(self.age_class, AGE_LABELS),
            "walk_speed_m_per_min": self.walk_speed,
            "max_walk_m": self.max_walk,
            "car": pd.Categorical.from_codes(self.car, CAR_KEYS),
            "can_book": self.can_book,
            "spur_m": self.spur,
            "theta": self.theta,
            "persona": self.persona,
            "registered": self.registered,
        })


def theta_from_uniform(u: np.ndarray, mean: float, conc: float) -> np.ndarray:
    """一様乱数 u をベータ分布 Beta(μκ, (1−μ)κ) の逆関数に通す（PLAN 3章3）。"""
    a, b = mean * conc, (1.0 - mean) * conc
    th = stats.beta.ppf(u, a, b)
    return np.clip(th, 1e-9, 1 - 1e-9)


def theta_mixture(u_layer: np.ndarray, u_theta: np.ndarray, pi0: float, low_max: float,
                  mean: float, conc: float) -> np.ndarray:
    """外出しやすさ θ（SPEC 6.2節、17.9節）。
    u_layer < π0 の人は「外出しない層」で θ = u_theta × theta_low_max（U(0, theta_low_max)）。
    それ以外は Beta(μκ, (1−μ)κ) の逆関数に u_theta を通す。"""
    beta = theta_from_uniform(u_theta, mean, conc)
    low = np.clip(u_theta * low_max, 1e-9, 1 - 1e-9)
    return np.where(u_layer < pi0, low, beta)


def assign_persona(car: np.ndarray, spur: np.ndarray, max_walk: np.ndarray) -> np.ndarray:
    """住民像（SPEC 6.3節）。S0 の条件で一度だけ付ける。"""
    out = np.empty(len(car), dtype="<U1")
    out[car == SELF] = "A"
    out[car == FAMILY] = "D"
    none = car == NONE
    out[none & (spur <= max_walk)] = "B"
    out[none & (spur > max_walk)] = "C"
    return out


def _categorical(u: np.ndarray, probs: np.ndarray) -> np.ndarray:
    cum = np.cumsum(probs) / np.sum(probs)
    return np.minimum(np.searchsorted(cum, u, side="right"), len(probs) - 1)


def n_elderly(ps: Params) -> int:
    return int(round(ps.get("population_total") * ps.get("elderly_share")))


def build_population(ps: Params, region: Region, master_seed: int) -> Population:
    n = n_elderly(ps)

    def u(label: str) -> np.ndarray:
        return stream(master_seed, "population", label).random(n)

    settlement = np.minimum((u("settlement") * region.n_settlements).astype(np.int64), region.n_settlements - 1)

    age_shares = ps.get("age_shares")
    age = _categorical(u("age"), np.array([age_shares[k] for k in AGE_KEYS]))

    speeds = ps.get("walk_speed_mps")                       # m/分に変換済み
    walk_speed = np.array([speeds[k] for k in AGE_KEYS])[age]

    p_cw = ps.get("p_cannot_walk_500m")
    cannot = u("cannot_walk") < np.array([p_cw[k] for k in AGE_KEYS])[age]
    lo, hi = ps.get("max_walk_lower_m"), ps.get("max_walk_upper_m")
    u_mw = u("max_walk")
    max_walk = np.where(cannot, lo + u_mw * (500.0 - lo), 500.0 + u_mw * (hi - 500.0))

    car_tab = ps.get("car_shares")
    u_car = u("car")
    car = np.empty(n, dtype=np.int64)
    for a, key in enumerate(AGE_KEYS):
        sel = age == a
        car[sel] = _categorical(u_car[sel], np.array([car_tab[key][c] for c in CAR_KEYS]))

    can_book = u("can_book") >= ps.get("p_cannot_book")
    spur = u("spur") * ps.get("spur_max_m")
    theta = theta_mixture(u("theta_layer"), u("theta"), ps.get("theta_low_share"), ps.get("theta_low_max"),
                          ps.get("theta_mean"), ps.get("theta_conc"))
    persona = assign_persona(car, spur, max_walk)
    # S2・S3 の DRT に登録して使う人（現実的な規模のシナリオ、12/18）。ほかの乱数の流れは変えない
    registered = u("drt_register") < ps.get("drt_register_share")
    return Population(settlement, age, walk_speed, max_walk, car, can_book, spur, theta, persona, registered)


def theta_uniforms(master_seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """θ のもとになる一様乱数（層を決めるもの、値を決めるもの）。キャリブレーションで θ を作り直すのに使う。"""
    return (stream(master_seed, "population", "theta_layer").random(n),
            stream(master_seed, "population", "theta").random(n))


def persona_table(pop: Population) -> pd.DataFrame:
    """住民像ごとの人数と割合（前期・後期の8区分）。表1の土台。"""
    df = pd.DataFrame({"persona": pop.persona, "stage": np.where(pop.is_old, "後期（75歳以上）", "前期（65〜74歳）")})
    t = df.groupby(["persona", "stage"]).size().unstack(fill_value=0)
    t["計"] = t.sum(axis=1)
    t.loc["計"] = t.sum(axis=0)
    t["割合"] = t["計"] / pop.n
    return t


def settlement_counts(pop: Population, n_settlements: int) -> np.ndarray:
    return np.bincount(pop.settlement, minlength=n_settlements)
