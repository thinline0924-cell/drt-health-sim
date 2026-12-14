"""段階2：region.py のテスト（SPEC 5章、13章 test_region.py）。"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim import region as G
from drtsim.params import load_params


def _toy() -> G.Region:
    # 幹線0：集落0（r=2,000）、集落1（r=5,000）／幹線1：集落2（r=3,000）
    return G.Region(valley=np.array([0, 0, 1]), r=np.array([2000.0, 5000.0, 3000.0]), n_valleys=2)


def test_settlement_distance_hand_examples() -> None:
    g = _toy()
    # 同じ幹線：|2,000 − 5,000| = 3,000
    assert g.settlement_distance(0, 1) == pytest.approx(3000.0)
    # 違う幹線：2,000 + 3,000 = 5,000
    assert g.settlement_distance(0, 2) == pytest.approx(5000.0)
    # 中心部（−1）と集落1：r = 5,000
    assert g.settlement_distance(G.CENTER_ID, 1) == pytest.approx(5000.0)
    assert g.settlement_distance(1, G.CENTER_ID) == pytest.approx(5000.0)
    assert g.settlement_distance(1, 1) == 0.0


def test_point_distance_with_spurs() -> None:
    g = _toy()
    home_a = G.Point(0, 300.0, 10)   # 集落0の住民10、枝道300m
    home_b = G.Point(1, 200.0, 11)   # 集落1の住民11、枝道200m
    home_c = G.Point(0, 150.0, 12)   # 集落0の住民12、枝道150m
    stop0 = G.Point(0, 0.0, G.NO_KEY)
    # 枝道を含む：300 + 3,000 + 200 = 3,500
    assert g.distance(home_a, home_b) == pytest.approx(3500.0)
    # 同じ集落の別の住居：300 + 150 = 450
    assert g.distance(home_a, home_c) == pytest.approx(450.0)
    # 同じ住居：0
    assert g.distance(home_a, home_a) == 0.0
    # 住居と自分の集落の停留所：枝道の長さ 300
    assert g.distance(home_a, stop0) == pytest.approx(300.0)
    # 住居と中心部：300 + 2,000 = 2,300
    assert g.distance(home_a, G.CENTER) == pytest.approx(2300.0)
    # 対称
    assert g.distance(home_b, home_a) == g.distance(home_a, home_b)


def test_build_region_shape_and_order() -> None:
    ps = load_params()
    g = G.build_region(ps, master_seed=1)
    assert len(g.r) == 71
    assert g.r.min() >= 500.0 and g.r.max() <= 30000.0
    # 番号は幹線の順、同じ幹線の中では r の小さい順（PLAN 3章6）
    order = np.lexsort((g.r, g.valley))
    assert np.array_equal(order, np.arange(len(g.r)))
    # 同じ種なら同じ町
    g2 = G.build_region(ps, master_seed=1)
    assert np.array_equal(g.r, g2.r) and np.array_equal(g.valley, g2.valley)


def test_distance_distribution_matches_bins() -> None:
    # 大きな標本で、各区間の割合が設定の確率（正規化後）と ±2ポイント以内
    ps = load_params(overrides={"n_settlements": 20000})
    g = G.build_region(ps, master_seed=7)
    table = G.distance_table(g, ps)
    for row in table:
        assert abs(row["actual"] - row["target"]) < 0.02, row
    # 正規化：0.305 / 0.992
    assert table[0]["target"] == pytest.approx(0.305 / 0.992)


def test_valley_assignment_uniform() -> None:
    ps = load_params(overrides={"n_settlements": 20000})
    g = G.build_region(ps, master_seed=3)
    shares = np.bincount(g.valley, minlength=4) / len(g.valley)
    assert np.all(np.abs(shares - 0.25) < 0.02)
