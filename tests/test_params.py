"""段階1：params.py と rng.py のテスト（SPEC 4章、13章 test_params.py）。"""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import pytest

from drtsim import params as P
from drtsim import rng as R


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "params.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


# ------------------------------------------------------------------ 検査


def test_missing_source_is_error(tmp_path: Path) -> None:
    path = _write(tmp_path, """
        sec:
          a:
            value: 1
            unit: m
            source: ""
            status: adopted
            range: null
    """)
    with pytest.raises(P.ParamError):
        P.load_params(path)


def test_assumed_without_range_warns(tmp_path: Path) -> None:
    path = _write(tmp_path, """
        sec:
          a:
            value: 1
            unit: m
            source: "調査中：仮定"
            status: assumed
            range: null
    """)
    ps = P.load_params(path)
    assert any("a" in w and "range" in w for w in ps.warnings)


def test_tbd_null_used_is_error(tmp_path: Path) -> None:
    path = _write(tmp_path, """
        sec:
          a:
            value: null
            unit: m
            source: "調査中"
            status: tbd
            range: null
    """)
    ps = P.load_params(path)  # 読み込みだけならエラーにしない
    with pytest.raises(P.ParamError):
        ps.get("a")


def test_tbd_with_value_warns_on_use(tmp_path: Path) -> None:
    path = _write(tmp_path, """
        sec:
          a:
            value: 3
            unit: count
            source: "調査中"
            status: tbd
            range: null
    """)
    ps = P.load_params(path)
    assert ps.get("a") == 3
    assert any("仮の値" in w for w in ps.warnings)


def test_unknown_status_is_error(tmp_path: Path) -> None:
    path = _write(tmp_path, """
        sec:
          a:
            value: 1
            unit: m
            source: "x"
            status: guessed
            range: null
    """)
    with pytest.raises(P.ParamError):
        P.load_params(path)


# ------------------------------------------------------------------ 単位の変換


def test_unit_conversion() -> None:
    # 30 km/h = 30,000 m ÷ 60 分 = 500 m/分
    assert P.to_internal(30, "km/h") == pytest.approx(500.0)
    # 1.03 m/s × 60 = 61.8 m/分
    assert P.to_internal(1.03, "m/s") == pytest.approx(61.8)
    # 30 秒 ÷ 60 = 0.5 分、3.17 秒/人 ÷ 60
    assert P.to_internal(30, "s") == pytest.approx(0.5)
    assert P.to_internal(3.17, "s/person") == pytest.approx(3.17 / 60)
    # "07:30" = 7 × 60 + 30 = 450 分
    assert P.to_internal("07:30", "clock") == pytest.approx(450.0)
    assert P.to_internal("17:00", "clock") == pytest.approx(1020.0)
    # 0.5 km = 500 m
    assert P.to_internal(0.5, "km") == pytest.approx(500.0)
    # 辞書は値ごとに変換する
    d = P.to_internal({"a": 1.0, "b": 0.5}, "m/s")
    assert d == pytest.approx({"a": 60.0, "b": 30.0})
    # 区間の表：low・high だけを変換し、share は変換しない。high=null はそのまま
    bins = P.to_internal([{"low": 0, "high": 5, "share": 0.3}, {"low": 20, "high": None, "share": 0.2}], "km")
    assert bins == [{"low": 0.0, "high": 5000.0, "share": 0.3}, {"low": 20000.0, "high": None, "share": 0.2}]
    # 変換しない単位
    assert P.to_internal(7, "person") == 7


def test_bad_clock_is_error() -> None:
    with pytest.raises(P.ParamError):
        P.to_internal("7時", "clock")


# ------------------------------------------------------------------ 本物の params.yaml


def test_real_params_load() -> None:
    ps = P.load_params()
    assert ps.get("n_days") == 28
    assert ps.get("drt_speed_kmh") == pytest.approx(500.0)
    assert ps.get("drt_shift_start") == pytest.approx(450.0)
    assert ps.get("r_max_km") == pytest.approx(30000.0)
    # 区別のため section.name でも引ける
    assert ps.get("drt.time_window_min") == 10
    # "none" は null（ほかの住民と同じ式）として扱う（PLAN 3章10）
    assert ps.get("steps_out_persona_c") is None
    # 調査中の一覧に r_max_km が入る
    names = [row["name"] for row in ps.under_investigation()]
    assert "r_max_km" in names and "n_days" not in names
    # 限界の節の一覧：出典が「調査中」か status が assumed（SPEC 4.1節、第8版）
    lim = [row["name"] for row in ps.limitations()]
    assert "tabu_tenure" in lim            # assumed だが出典は「本研究の仮定」
    assert "r_max_km" in lim and "n_days" not in lim
    # auto は特別な値としてそのまま返す
    assert ps.get("n_vehicles") == "auto"


def test_overrides() -> None:
    ps = P.load_params(overrides={"p_center": 0.34, "drt.vehicle_capacity": 4})
    assert ps.get("p_center") == pytest.approx(0.34)
    assert ps.get("vehicle_capacity") == 4
    assert ps.overrides == {"demand.p_center": 0.34, "drt.vehicle_capacity": 4}
    # car_shares は range の名前で上書きできる（SPEC 12.3節）
    ps2 = P.load_params(overrides={"car_shares": "national"})
    assert ps2.get("car_shares")["age_85_plus"]["none"] == pytest.approx(0.523)
    with pytest.raises(P.ParamError):
        P.load_params(overrides={"no_such_param": 1})


def test_used_dump_contains_overrides_and_warnings() -> None:
    ps = P.load_params(overrides={"p_center": 0.8})
    dumped = ps.used_dict()
    assert dumped["demand"]["p_center"]["value"] == 0.8
    assert "warnings" in dumped["_run"]
    assert dumped["_run"]["overrides"] == {"demand.p_center": 0.8}


# ------------------------------------------------------------------ 乱数の種（SPEC 4.2節）


def test_streams_are_reproducible_and_independent() -> None:
    a = R.stream(1, "population", "age").random(5)
    b = R.stream(1, "population", "age").random(5)
    c = R.stream(1, "population", "car").random(5)
    d = R.stream(2, "population", "age").random(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a, d)


def test_unknown_stream_is_error() -> None:
    with pytest.raises(ValueError):
        R.stream(1, "scenario")
