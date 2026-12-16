"""experiment.py の計画（ジョブの作り方）のテスト。計算そのものは回さない。"""
from __future__ import annotations

from pathlib import Path

import yaml

from drtsim import experiment as E
from drtsim.params import load_params

CFG = Path(__file__).resolve().parents[1] / "configs" / "experiments"


def _plan(tmp_path, method="tabu", seed_limit=2, parts=("base", "sensitivity", "fleet")):
    ps = load_params()
    base = yaml.safe_load((CFG / "base.yaml").read_text(encoding="utf-8"))
    sens = yaml.safe_load((CFG / "sensitivity.yaml").read_text(encoding="utf-8"))
    return ps, *E.build_plan(ps, base, sens, method, {}, tmp_path, parts, seed_limit)


def test_s0_key_ignores_drt_and_health(tmp_path) -> None:
    ps = load_params()
    k1, _ = E.job_key(ps, "S0", 1, {}, None)
    k2, _ = E.job_key(ps, "S0", 1, {"time_window_min": 30, "steps_out": 5865}, 32)
    k3, _ = E.job_key(ps, "S0", 1, {"q_family": 0.0}, None)
    assert k1 == k2 and k1 != k3
    # DRT のシナリオには DRT の設定が効く。歩数の設定は効かない
    a, _ = E.job_key(ps, "S3", 1, {}, 32)
    b, _ = E.job_key(ps, "S3", 1, {"time_window_min": 30}, 32)
    c, _ = E.job_key(ps, "S3", 1, {"steps_out": 5865}, 32)
    assert a != b and a == c


def test_health_rows_reuse_base_runs(tmp_path) -> None:
    ps, groups, jobs = _plan(tmp_path)
    g = {x.name: x for x in groups}
    assert g["steps_out=5,865歩"].jobs == g["base10"].jobs
    assert g["access_baseline=徒歩の平均を引く"].jobs == g["base10"].jobs


def test_only_rows_reuse_base_for_other_scenarios(tmp_path) -> None:
    ps, groups, jobs = _plan(tmp_path)
    g = {x.name: x for x in groups}
    tb = g["transfer_buffer_min=0"]
    assert tb.jobs["S3/1"] == g["base10"].jobs["S3/1"]
    assert tb.jobs["S2/1"] != g["base10"].jobs["S2/1"]


def test_fleet_at_auto_is_base_run(tmp_path) -> None:
    ps, groups, jobs = _plan(tmp_path)
    g = {x.name: x for x in groups}
    from drtsim.simulate import auto_vehicles
    n = auto_vehicles(ps, "S2")["n_vehicles"]
    assert g[f"n_vehicles={n}"].jobs["S3/1"] == g["base"].jobs["S3/1"]


def test_insertion_method_keeps_tabu_rows(tmp_path) -> None:
    ps, groups, jobs = _plan(tmp_path, method="insertion")
    g = {x.name: x for x in groups}
    assert g["time_window_min=30"].method == "insertion_only"
    assert g["tabu_tenure=5"].method == "insertion_tabu"
    assert g["base"].method == "insertion_tabu"


def test_insertion_method_uses_finished_tabu_results(tmp_path) -> None:
    """タブーサーチで全部済んでいる行は、挿入法に切り替えてもタブーの結果を使う。"""
    ps, groups, jobs = _plan(tmp_path, method="tabu")
    g = {x.name: x for x in groups}
    for k in g["time_window_min=30"].jobs.values():
        (tmp_path / f"{k}.json").write_text("{}", encoding="utf-8")
    ps, groups2, _ = _plan(tmp_path, method="insertion")
    g2 = {x.name: x for x in groups2}
    assert g2["time_window_min=30"].method == "insertion_tabu"
    assert g2["time_window_min=5"].method == "insertion_only"


def test_insertion_method_does_not_add_tabu_jobs(tmp_path) -> None:
    """挿入法に切り替えたとき、まだ済んでいないタブーサーチのジョブを計画に入れない。"""
    ps, groups, jobs = _plan(tmp_path, method="insertion")
    g = {x.name: x for x in groups}
    used = {k for x in groups for k in x.jobs.values()}
    assert set(jobs) == used
    tabu_tw, _ = E.job_key(ps, "S3", 1, {"time_window_min": 30}, jobs[g["base"].jobs["S3/1"]].n_vehicles)
    assert tabu_tw not in jobs
