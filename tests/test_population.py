"""段階3：population.py のテスト（SPEC 6章、13章 test_population.py）。"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim import population as M
from drtsim.params import load_params
from drtsim.region import build_region


@pytest.fixture(scope="module")
def big():
    # 大きな標本：人口を増やして割合の検査をする
    ps = load_params(overrides={"population_total": 1_000_000})
    g = build_region(ps, 11)
    return ps, M.build_population(ps, g, 11)


def test_size_default() -> None:
    ps = load_params()
    g = build_region(ps, 1)
    pop = M.build_population(ps, g, 1)
    # round(13,185 × 0.397) = round(5,234.4) = 5,234
    assert pop.n == 5234
    assert pop.settlement.min() >= 0 and pop.settlement.max() < g.n_settlements


def test_age_shares(big) -> None:
    ps, pop = big
    shares = np.bincount(pop.age_class, minlength=5) / pop.n
    target = np.array(list(ps.get("age_shares").values()))
    assert np.all(np.abs(shares - target) < 0.005)


def test_car_shares_by_age(big) -> None:
    ps, pop = big
    table = ps.get("car_shares")
    for a, key in enumerate(M.AGE_KEYS):
        sel = pop.age_class == a
        for c, ckey in enumerate(M.CAR_KEYS):
            share = np.mean(pop.car[sel] == c)
            assert abs(share - table[key][ckey]) < 0.01, (key, ckey)


def test_walk_and_spur_ranges(big) -> None:
    ps, pop = big
    assert pop.max_walk.min() >= 100.0 and pop.max_walk.max() <= 1500.0
    assert pop.spur.min() >= 0.0 and pop.spur.max() <= 1000.0
    # 75歳以上で500mを歩けない割合 0.6、75歳未満 0.2
    old = pop.age_class >= 2
    assert abs(np.mean(pop.max_walk[old] < 500) - 0.6) < 0.01
    assert abs(np.mean(pop.max_walk[~old] < 500) - 0.2) < 0.01
    # 歩く速さ（m/分）：80〜84歳は 0.50 m/s × 60 = 30 m/分
    assert np.allclose(pop.walk_speed[pop.age_class == 3], 30.0)
    assert abs(np.mean(~pop.can_book) - 0.1) < 0.01


def test_theta_distribution(big) -> None:
    # 確率 π0 で外出しない層 U(0, theta_low_max)、それ以外は Beta（SPEC 6.2節、17.9節）
    # 平均 = π0 × theta_low_max / 2 ＋ (1 − π0) × μ
    ps, pop = big
    pi0, lo, mu = ps.get("theta_low_share"), ps.get("theta_low_max"), ps.get("theta_mean")
    assert np.all((pop.theta > 0) & (pop.theta < 1))
    assert abs(pop.theta.mean() - (pi0 * lo / 2 + (1 - pi0) * mu)) < 0.01


def test_theta_mixture_hand_example() -> None:
    # 層の一様乱数が π0 未満の人は θ = u × theta_low_max
    u_layer = np.array([0.05, 0.5])
    u_theta = np.array([0.5, 0.5])
    th = M.theta_mixture(u_layer, u_theta, pi0=0.1, low_max=0.1, mean=0.8, conc=5.0)
    assert th[0] == pytest.approx(0.05)          # 0.5 × 0.1
    # 2人目は Beta(4, 1) の中央値 = 0.5^(1/4) ≈ 0.8409
    assert th[1] == pytest.approx(0.5 ** 0.25, rel=1e-6)
    # π0 = 0 なら全員ベータ分布
    th0 = M.theta_mixture(u_layer, u_theta, pi0=0.0, low_max=0.1, mean=0.8, conc=5.0)
    assert th0[0] == pytest.approx(0.5 ** 0.25, rel=1e-6)


def test_persona_rules() -> None:
    # 規則どおりに付くか（SPEC 6.3節）。手で作った5人。
    car = np.array([M.SELF, M.FAMILY, M.NONE, M.NONE, M.NONE])
    spur = np.array([900.0, 900.0, 300.0, 300.0, 301.0])
    max_walk = np.array([100.0, 100.0, 500.0, 300.0, 300.0])
    got = M.assign_persona(car, spur, max_walk)
    # 運転→A、家族→D（歩けなくても）、なし＆300≤500→B、なし＆300≤300→B（境界は歩ける）、なし＆301>300→C
    assert list(got) == ["A", "D", "B", "B", "C"]


def test_same_seed_same_population() -> None:
    ps = load_params()
    g = build_region(ps, 2)
    a = M.build_population(ps, g, 2)
    b = M.build_population(ps, g, 2)
    assert a.to_frame().equals(b.to_frame())


def test_attribute_streams_are_separate() -> None:
    # 予約できない人の割合を変えても、ほかの属性は変わらない（PLAN 3章2）
    ps = load_params()
    ps2 = load_params(overrides={"p_cannot_book": 0.3})
    g = build_region(ps, 3)
    a = M.build_population(ps, g, 3)
    b = M.build_population(ps2, g, 3)
    assert np.array_equal(a.spur, b.spur) and np.array_equal(a.car, b.car) and np.array_equal(a.theta, b.theta)
    assert not np.array_equal(a.can_book, b.can_book)
