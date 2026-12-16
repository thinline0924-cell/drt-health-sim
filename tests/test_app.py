"""画面のサーバー：フォルダの一覧、結果の読み込み、図の一覧、HTTP の応答。"""
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pandas as pd
import pytest

from drtsim.app import data as D
from drtsim.app.server import Handler


@pytest.fixture()
def outputs(tmp_path, monkeypatch):
    d = tmp_path / "20261216_022104_experiment"
    (d / "runs").mkdir(parents=True)
    (d / "tables").mkdir()
    state = {"params": "x", "method": "tabu", "groups": [{"name": "base", "kind": "base", "jobs": {"S0/1": "k1", "S3/1": "k2"}}]}
    (d / "state.json").write_text(json.dumps(state), encoding="utf-8")
    (d / "runs" / "k1.json").write_text("{}", encoding="utf-8")
    pd.DataFrame([
        {"シナリオ": "S0", "指標": "閉じこもりの割合", "平均": 0.07, "2.5%": 0.06, "97.5%": 0.08, "回数": 30},
        {"シナリオ": "S3", "指標": "閉じこもりの割合", "平均": 0.068, "2.5%": 0.06, "97.5%": 0.077, "回数": 30},
        {"シナリオ": "S3", "指標": "成立率", "平均": 0.81, "2.5%": float("nan"), "97.5%": float("nan"), "回数": 30},
    ]).to_csv(d / "tables" / "base_summary_ci.csv", index=False, encoding="utf-8-sig")
    monkeypatch.setattr(D, "OUTPUTS", tmp_path)
    return d


def test_folders_counts_done_jobs(outputs):
    f = D.folders()[0]
    assert f["label"] == "12月16日 02:21"
    assert (f["done"], f["total"]) == (1, 2)


def test_results_reads_ci_table(outputs):
    r = D.results(outputs)
    assert r["ready"] and r["scenarios"] == ["S0", "S3"]
    assert r["metrics"]["閉じこもりの割合"]["S3"]["mean"] == pytest.approx(0.068)
    assert r["metrics"]["成立率"]["S3"]["lo"] is None          # NaN は null にする


def test_folder_path_rejects_outside(outputs):
    with pytest.raises(ValueError):
        D.folder_path("../etc")


def test_server_answers_json_and_static(outputs):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        fs = json.loads(urllib.request.urlopen(base + "/api/folders").read())
        assert fs[0]["name"] == outputs.name
        r = json.loads(urllib.request.urlopen(base + "/api/results").read())
        assert r["ready"]
        html = urllib.request.urlopen(base + "/").read().decode("utf-8")
        assert "DRT健康シミュレーター" in html
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/static/../data.py")
        assert e.value.code == 404
    finally:
        srv.shutdown()


def test_progress_by_part(outputs):
    pr = D.progress(outputs)
    assert pr["parts"] == [{"kind": "base", "name": "基本の実験", "done": 1, "total": 2}]
    assert (pr["done"], pr["total"]) == (1, 2)


def test_params_sections_have_items():
    p = D.params()
    names = [s["name"] for s in p["sections"]]
    assert "DRT" in names and "歩数と医療費" in names
    n_days = next(it for s in p["sections"] for it in s["items"] if it["key"] == "n_days")
    assert n_days["value"] == 28 and n_days["status"] == "adopted"


def test_sensitivity_without_summary_is_empty(outputs):
    assert D.sensitivity(outputs)["rows"] == []


def test_runner_rejects_unknown_job():
    from drtsim.app.runner import Runner
    r = Runner()
    with pytest.raises(ValueError):
        r.start("rm")
    st = r.status()
    assert st["running"] is False and st["lines"] == []
