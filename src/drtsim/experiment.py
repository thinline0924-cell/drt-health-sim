"""M9 実験（SPEC 12章）：基本実験、一つずつ動かす感度分析、DRT の台数の実験。

使い方（どれもリポジトリのフォルダで）：
  uv run python -m drtsim.experiment estimate            所要時間の見積もり（数分かかる）
  uv run python -m drtsim.experiment run                 全部を回す（途中で止めても、同じコマンドで続きから）
  uv run python -m drtsim.experiment run --method insertion
                                                         感度分析と図7を挿入法だけで回す（タブーに関わる行を除く）
  uv run python -m drtsim.experiment figures             いまある結果で表と図を作る（途中でも作れる）

しくみ：
- 1回の実行（シナリオ × master_seed × 設定）を「ジョブ」とし、終わるたびに outputs/<日時>_experiment/runs/ に保存する。
  止めたあと同じコマンドを打つと、終わっていないジョブだけを回す。
- ジョブの名前は、交通の計算に効く設定だけから作る。歩数・医療費の設定（health）は後処理なので、
  その行は基本の結果を使い回し、追加の計算はない。
- params.yaml を変えると、別のフォルダで最初からになる（混ざらないように）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .params import Params, load_params

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
CONFIGS = ROOT / "configs" / "experiments"
SCENARIOS = ["S0", "S1", "S2", "S3"]
NOT_TRANSPORT = {"health"}           # 交通の計算に効かない節
NOT_S0 = {"drt", "health"}           # S0 に効かない節
TABU_KEEP_DEFAULT = ("dispatch_method", "tabu_tenure")


# ------------------------------------------------------------------ 設定とジョブ


@dataclass
class Job:
    key: str
    scenario: str
    seed: int
    overrides: dict
    n_vehicles: int | None
    keep_history: bool = False       # タブーサーチの収束（図10）を残す
    phase: int = 0                   # 0 基本、1 感度分析、2 台数（この順に回す）


@dataclass
class Group:
    """一つの設定（基本、または感度分析の一つの値、または台数の一つの値）。"""
    name: str
    kind: str                        # base / sensitivity / fleet
    param: str
    label: str
    overrides: dict                  # health を含むすべての上書き
    seeds: dict                      # シナリオ → seed の一覧
    jobs: dict = field(default_factory=dict)   # "S2/7" → ジョブの key
    method: str = ""                 # 配車の方法（insertion_tabu / insertion_only）
    n_vehicles: int | None = None


def _seed_list(spec) -> list[int]:
    a, b = spec
    return list(range(int(a), int(b) + 1))


def _section(ps: Params, name: str) -> str:
    return ps.full_name(name).split(".", 1)[0]


def job_key(ps: Params, scenario: str, seed: int, overrides: dict, n_vehicles: int | None) -> tuple[str, dict]:
    """交通の計算に効く設定だけから名前を作る。S0 には DRT の設定も効かない。"""
    skip = NOT_S0 if scenario == "S0" else NOT_TRANSPORT
    eff = {ps.full_name(k): v for k, v in overrides.items() if _section(ps, k) not in skip}
    nv = None if scenario == "S0" else n_vehicles
    blob = json.dumps({"s": scenario, "seed": seed, "o": eff, "n": nv}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16], eff


# 既定値のままなら結果を変えないパラメータ（後から足したもの）。既定値のときは指紋から外し、
# 前からの実験のフォルダを続きから回せるようにする（12/18 監査）
NEUTRAL_DEFAULTS = {"drt_register_share": 1.0, "drt_use_prob": 1.0}
# 歩数の後処理だけに効き、交通の計算（保存した各実行）を変えないので、値によらず指紋から外すもの
POSTPROCESS_ONLY = {"steps_out_drt_target"}


def params_fingerprint() -> str:
    import yaml
    raw = yaml.safe_load((ROOT / "configs" / "params.yaml").read_text(encoding="utf-8"))
    for sec in raw.values():
        if isinstance(sec, dict):
            for k, dv in NEUTRAL_DEFAULTS.items():
                if isinstance(sec.get(k), dict) and sec[k].get("value") == dv:
                    del sec[k]
            for k in POSTPROCESS_ONLY:
                sec.pop(k, None)
    if not any(k in sec for sec in raw.values() if isinstance(sec, dict) for k in NEUTRAL_DEFAULTS):
        # 足したパラメータがすべて既定値なら、足す前の params.yaml と同じ指紋になるよう元のファイルの形で数える
        txt = (ROOT / "configs" / "params.yaml").read_text(encoding="utf-8")
        txt = _strip_neutral_blocks(txt)
        return hashlib.sha1(txt.encode("utf-8")).hexdigest()[:10]
    return hashlib.sha1(json.dumps(raw, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:10]


def _strip_neutral_blocks(txt: str) -> str:
    """params.yaml の文字列から、既定値の NEUTRAL_DEFAULTS の項目（キーの行とその下の字下げされた行）を除く。"""
    out, skip = [], False
    for line in txt.splitlines(keepends=True):
        key = line.strip().rstrip(":")
        if line.startswith("  ") and not line.startswith("    ") and (key in NEUTRAL_DEFAULTS or key in POSTPROCESS_ONLY):
            skip = True
            continue
        if skip and line.startswith("    "):
            continue
        skip = False
        out.append(line)
    return "".join(out)


def _label(v) -> str:
    return str(v)


def build_plan(ps: Params, base_cfg: dict, sens_cfg: dict, method: str, calib: dict[str, dict],
               runs: Path, parts: tuple[str, ...] = ("base", "sensitivity", "fleet"),
               seed_limit: int | None = None, extra: dict | None = None) -> tuple[list[Group], dict[str, Job]]:
    """実験の全体の計画。calib はキャリブレーションの結果（グループ名 → θ の上書き）。
    method が insertion のとき、感度分析と台数の行は挿入法だけにする。ただし keep_tabu の行と、
    タブーサーチの結果がすでに全部そろっている行はタブーサーチのまま（済んだ計算を捨てない）。"""
    from .simulate import auto_vehicles, fleet_sweep_grid
    n_auto = {"S1": auto_vehicles(ps, "S1")["n_vehicles"], "S2": auto_vehicles(ps, "S2")["n_vehicles"]}
    n_auto["S3"] = n_auto["S2"]

    def lim(seeds):
        return seeds[:seed_limit] if seed_limit else seeds

    groups: list[Group] = []
    jobs: dict[str, Job] = {}

    def add(g: Group, scen: list[str], base_group: Group | None = None, reuse: tuple[str, ...] = (),
            register: bool = True):
        if extra:
            g.overrides = {**extra, **g.overrides}
        for sc in scen:
            for s in g.seeds[sc]:
                if sc in reuse and base_group is not None:
                    g.jobs[f"{sc}/{s}"] = base_group.jobs[f"{sc}/{s}"]
                    continue
                nv = g.n_vehicles if g.n_vehicles is not None else n_auto.get(sc)
                key, eff = job_key(ps, sc, s, g.overrides, nv)
                g.jobs[f"{sc}/{s}"] = key
                if register and key not in jobs:
                    jobs[key] = Job(key, sc, s, eff, None if sc == "S0" else nv,
                                    keep_history=(g.kind == "base" and s == 1 and sc in ("S2", "S3")),
                                    phase={"base": 0, "sensitivity": 1, "fleet": 2}[g.kind])
        if register:
            groups.append(g)

    def done(g: Group) -> bool:
        return all((runs / f"{k}.json").exists() for k in g.jobs.values())

    def choose_method(g: Group, scen: list[str], keep: bool, base_group: Group | None, reuse=()) -> Group:
        """挿入法だけに切り替えるか決める。タブーで全部済んでいれば、そのまま使う。"""
        if method != "insertion" or keep:
            g.method = ps.with_overrides(g.overrides).get("dispatch_method")
            add(g, scen, base_group, reuse)
            return g
        trial = Group(**{**asdict(g), "jobs": {}})
        add(trial, scen, base_group, reuse, register=False)
        if done(trial):
            trial.jobs = {}
            trial.overrides = g.overrides
            trial.method = "insertion_tabu"
            add(trial, scen, base_group, reuse)
            return trial
        g.overrides = {**g.overrides, "dispatch_method": "insertion_only"}
        g.method = "insertion_only"
        add(g, scen, base_group, reuse)
        return g

    if "base" in parts:
        seeds = {sc: lim(_seed_list(base_cfg["seeds"][sc])) for sc in SCENARIOS}
        add(Group("base", "base", "", "基本", {}, seeds, method=ps.get("dispatch_method")), SCENARIOS)

    if "sensitivity" in parts:
        s_seeds = lim(_seed_list(sens_cfg["seeds"]))
        # 比べる相手：基本の seed 1〜10（基本の計画に含まれている）
        base10 = Group("base10", "sensitivity", "base", "基本", {}, {sc: s_seeds for sc in SCENARIOS},
                       method=ps.get("dispatch_method"))
        add(base10, ["S0", "S2", "S3"])
        for row in sens_cfg["rows"]:
            p = row["param"]
            scen = row.get("only") or sens_cfg["scenarios"]
            reuse = tuple(sc for sc in sens_cfg["scenarios"] if sc not in scen)
            for v in row["values"]:
                label = v["label"] if isinstance(v, dict) and "label" in v else _label(v)
                value = v["value"] if isinstance(v, dict) and "value" in v else v
                name = f"{p}={label}"
                ov = {p: value, **calib.get(name, {})}
                g = Group(name, "sensitivity", p, label, ov, {sc: s_seeds for sc in SCENARIOS})
                health_only = _section(ps, p) in NOT_TRANSPORT
                if health_only:
                    g.method = base10.method
                    add(g, sens_cfg["scenarios"])
                else:
                    choose_method(g, sens_cfg["scenarios"], bool(row.get("keep_tabu")), base10, reuse)

    if "fleet" in parts:
        f_seeds = lim(_seed_list(sens_cfg["fleet"]["seeds"]))
        grid = fleet_sweep_grid(n_auto["S2"], float(ps.get("fleet_sweep_max_factor")))
        for n in grid:
            g = Group(f"n_vehicles={n}", "fleet", "n_vehicles", str(n), {}, {sc: f_seeds for sc in SCENARIOS},
                      n_vehicles=n)
            choose_method(g, sens_cfg["fleet"]["scenarios"], False, None)
    return groups, jobs


# ------------------------------------------------------------------ 1回の実行（並列の各プロセスで動く）


def run_job(job: dict, runs_dir: str) -> tuple[str, float]:
    from .simulate import _drt_summary, build_world, simulate
    j = Job(**job)
    t0 = time.perf_counter()
    ps = load_params(overrides=j.overrides)
    world = build_world(ps, j.seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = simulate(ps, j.scenario, j.seed, world, j.n_vehicles)
    o, pop = res.outings, world.pop
    out = Path(runs_dir)
    save_arrays(out / f"{j.key}.npz", j.scenario, o.want, o.center, o.success, o.mode, o.reason, o.walk_m,
                pop, world.region.r[pop.settlement], keep_reason=(j.phase == 0))
    info = {k: v for k, v in res.info.items() if k != "days"}
    meta: dict[str, Any] = {**asdict(j), "seconds": time.perf_counter() - t0, "info": info,
                            "s0_key": job_key(load_params(), "S0", j.seed, j.overrides, None)[0]}
    if j.scenario != "S0":
        meta["drt"] = {k: (None if isinstance(v, float) and np.isnan(v) else v)
                       for k, v in _drt_summary(res, world).items()}
        days = res.info.get("days", [])
        meta["days_brief"] = [{k: d.get(k) for k in ("pairs", "insertion_m", "insertion_ok", "tabu_m", "final_m",
                                                     "final_ok")} for d in days]
        if j.keep_history and days and "tabu" in days[0]:
            t = days[0]["tabu"]
            meta["tabu_day0"] = {"start_m": t["start_m"], "end_m": t["end_m"],
                                 **{ph: {k: np.asarray(v).tolist() for k, v in t[ph].items()} for ph in ("spi", "sbr")}}
    tmp = out / f"{j.key}.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, default=_json_default), encoding="utf-8")
    tmp.replace(out / f"{j.key}.json")      # json があれば「済み」。書きかけを済みと見なさない
    return j.key, meta["seconds"]


def save_arrays(path: Path, scenario: str, want, center, success, mode, reason, walk_m, pop, road_m,
                keep_reason: bool = True) -> None:
    """1回の実行の記録を小さく保存する（1件 20KB ほど。GitHub に置けるように）。
    町・住民・希望はシナリオによらないので、S0 の記録にだけ入れる（ほかは S0 から補う）。
    徒歩の距離は 0.1m 単位の整数にする（枝道は最大でも数 km なので収まる）。待ち時間・乗車時間は json の要約に入っている。"""
    assert np.array_equal(success, mode != 0)          # 成立した日だけ手段がある。成立は手段から戻せる
    arrs = {"mode": mode.astype(np.int8), "walk_dm": np.round(np.asarray(walk_m, float) * 10).astype(np.uint16)}
    if keep_reason:                                     # 不成立の理由は基本実験だけ（図9と表に使う）
        arrs["reason"] = reason.astype(np.int8)
    if scenario == "S0":
        arrs.update(want=want, center=center, persona=pop.persona.astype("U1"), is_old=pop.is_old,
                    walk_speed=pop.walk_speed.astype(np.float32), can_book=pop.can_book, car=pop.car.astype(np.int8),
                    spur=pop.spur.astype(np.float32), max_walk=pop.max_walk.astype(np.float32),
                    age_class=pop.age_class.astype(np.int8), road_m=np.asarray(road_m, np.float32))
    np.savez_compressed(path, **arrs)


def pack_folder(folder: Path) -> int:
    """古い形（大きい記録）の runs を小さい形に直す。直した件数を返す。"""
    ps = load_params()
    n = 0
    for jp in sorted((folder / "runs").glob("*.json")):
        meta = json.loads(jp.read_text(encoding="utf-8"))
        z = np.load(jp.with_suffix(".npz"))
        if "success" not in z.files and "s0_key" in meta:
            continue
        a = {k: z[k] for k in z.files}
        pop = SimpleNamespace(persona=a.get("persona"), is_old=a.get("is_old"), walk_speed=a.get("walk_speed"),
                              can_book=a.get("can_book"), car=a.get("car"), spur=a.get("spur"),
                              max_walk=a.get("max_walk"), age_class=a.get("age_class"))
        walk = a["walk_m"] if "walk_m" in a else a["walk_dm"] / 10.0
        save_arrays(jp.with_suffix(".npz"), meta["scenario"], a.get("want"), a.get("center"), a["success"],
                    a["mode"], a["reason"], walk, pop, a.get("road_m"), keep_reason=meta.get("phase", 0) == 0)
        meta["s0_key"] = job_key(ps, "S0", meta["seed"], meta["overrides"], None)[0]
        jp.write_text(json.dumps(meta, ensure_ascii=False, default=_json_default), encoding="utf-8")
        n += 1
    return n


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


# ------------------------------------------------------------------ キャリブレーション（感度分析の「必要」の行）


def _calib_one(name: str, overrides: dict, seeds: list[int]) -> tuple[str, dict]:
    """やり直しのキャリブレーション。許容差（tolerance_pt）に収まらなければ、探す範囲を広げて探し直し、
    外れの小さい方を使う。それでも収まらない設定は pass = False（表と図で「※参考」とする）。"""
    from .calibrate import calibrate

    def once(ov: dict) -> dict:
        ps = load_params(overrides=ov)
        best, per_seed = calibrate(ps, seeds)
        tgt = ps.get("target_outing_freq")
        shares = {k: float(per_seed[k].mean()) for k in ["daily", "every_2_3_days", "weekly", "rarely"]}
        worst = max(abs(shares[k] - tgt[k]) * 100 for k in tgt)
        return {"theta_low_share": float(best.pi0), "theta_mean": float(best.mu), "theta_conc": float(best.kappa),
                "err": float(best.err), "shares": shares, "worst_pt": float(worst),
                "pass": bool(worst <= float(ps.get("tolerance_pt")) + 1e-9)}

    res = once(overrides)
    res["retried"] = False
    if not res["pass"]:
        ps = load_params(overrides=overrides)
        wide = once({**overrides, "theta_conc_bounds": ps.get("theta_conc_bounds_retry"),
                     "theta_mean_bounds": ps.get("theta_mean_bounds_retry")})
        wide["retried"] = True
        if wide["worst_pt"] < res["worst_pt"]:
            res = wide
        else:
            res["retried"] = True
    return name, res


def calibration_flags(folder: Path) -> dict[str, bool]:
    """やり直しのキャリブレーションが許容差に収まったか（設定の名前 → 真偽）。古い結果で印がないものは数え直す。"""
    path = folder / "calibration.json"
    if not path.exists():
        return {}
    have = json.loads(path.read_text(encoding="utf-8"))
    ps = load_params()
    tgt, tol = ps.get("target_outing_freq"), float(ps.get("tolerance_pt"))
    out = {}
    for k, v in have.items():
        if "pass" in v:
            out[k] = bool(v["pass"])
        else:
            out[k] = max(abs(v["shares"][b] - tgt[b]) * 100 for b in tgt) <= tol + 1e-9
    return out


def calibrations(ps: Params, sens_cfg: dict, folder: Path, n_jobs: int) -> dict[str, dict]:
    from joblib import Parallel, delayed
    path = folder / "calibration.json"
    have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = []
    for row in sens_cfg["rows"]:
        if not row.get("recalibrate"):
            continue
        for v in row["values"]:
            label = v["label"] if isinstance(v, dict) and "label" in v else _label(v)
            value = v["value"] if isinstance(v, dict) and "value" in v else v
            name = f"{row['param']}={label}"
            if name not in have:
                todo.append((name, {row["param"]: value}))
    if todo:
        seeds = list(range(1, int(ps.get("n_seeds_calibration")) + 1))
        print(f"キャリブレーションのやり直し：{len(todo)} 件（1件 1〜2分）", flush=True)
        for name, res in Parallel(n_jobs=n_jobs)(delayed(_calib_one)(n, o, seeds) for n, o in todo):
            have[name] = res
            mark = "" if res["pass"] else f"（許容差に収まらない：最大 {res['worst_pt']:.1f} ポイント → 参考扱い）"
            print(f"  {name}：π0={res['theta_low_share']:.4f} μ={res['theta_mean']:.4f} κ={res['theta_conc']:.2f}{mark}",
                  flush=True)
        path.write_text(json.dumps(have, ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: {kk: v[kk] for kk in ("theta_low_share", "theta_mean", "theta_conc")} for k, v in have.items()}


# ------------------------------------------------------------------ フォルダ


def find_folder(new: bool) -> Path:
    """同じ params.yaml で途中まで回したフォルダがあれば、それを使う。"""
    fp = params_fingerprint()
    if not new and OUTPUTS.exists():
        for d in sorted(OUTPUTS.glob("*_experiment"), reverse=True):
            st = d / "state.json"
            if st.exists() and json.loads(st.read_text(encoding="utf-8")).get("params") == fp:
                return d
    from datetime import datetime
    d = OUTPUTS / f"{datetime.now():%Y%m%d_%H%M%S}_experiment"
    (d / "runs").mkdir(parents=True, exist_ok=True)
    return d


def write_state(folder: Path, ps: Params, groups: list[Group], method: str) -> None:
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    gc = folder / "git_commit.txt"     # 始めたときのコミットを残し、続きから回したときは書き足す（監査）
    if not gc.exists():
        gc.write_text(commit or "unknown", encoding="utf-8")
    elif commit and commit not in gc.read_text(encoding="utf-8"):
        with open(gc, "a", encoding="utf-8") as f:
            f.write(f"\n続きから回したときのコミット：{commit}")
    if not (folder / "params_used.yaml").exists():
        ps.dump_used(folder / "params_used.yaml")
    state = {"params": params_fingerprint(), "method": method,
             "groups": [asdict(g) for g in groups]}
    (folder / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def load_groups(folder: Path) -> list[Group]:
    st = json.loads((folder / "state.json").read_text(encoding="utf-8"))
    return [Group(**g) for g in st["groups"]]


# ------------------------------------------------------------------ 実行


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}時間{sec % 3600 // 60:02d}分" if sec >= 3600 else f"{sec // 60}分{sec % 60:02d}秒"


def _cls(j: Job, ps: Params) -> str:
    if j.scenario == "S0":
        return "S0"
    method = j.overrides.get("drt.dispatch_method", ps.get("dispatch_method"))
    if j.scenario == "S1":
        method = ps.get("s1_dispatch_method")
    return f"{j.scenario}:{method}:{j.n_vehicles}"


def default_jobs() -> int:
    """並列の数：論理コアの数の半分（ノートPCの 4コア8スレッドなら 4）。メモリは1プロセス 0.5GB 程度。"""
    return max(1, (os.cpu_count() or 2) // 2)


def run(method: str, n_jobs: int, parts: tuple[str, ...], new: bool, seed_limit: int | None,
        estimates: dict | None = None, days: int | None = None) -> Path:
    from joblib import Parallel, delayed
    ps = load_params()
    base_cfg = yaml.safe_load((CONFIGS / "base.yaml").read_text(encoding="utf-8"))
    sens_cfg = yaml.safe_load((CONFIGS / "sensitivity.yaml").read_text(encoding="utf-8"))
    folder = find_folder(new)
    runs = folder / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    print(f"出力のフォルダ：{folder}", flush=True)
    calib = calibrations(ps, sens_cfg, folder, n_jobs) if "sensitivity" in parts else {}
    groups, jobs = build_plan(ps, base_cfg, sens_cfg, method, calib, runs, parts, seed_limit,
                              {"n_days": days} if days else None)
    write_state(folder, ps, groups, method)
    todo = [j for j in jobs.values() if not (runs / f"{j.key}.json").exists()]
    # 基本 → 感度分析 → 台数の順に、重いものから
    order = {k: i for i, k in enumerate(jobs)}
    weight = {"S0": 0, "S1": 2, "S2": 1, "S3": 3}
    todo.sort(key=lambda j: (j.phase, -weight[j.scenario], -(j.n_vehicles or 0), order[j.key]))
    print(f"ジョブ：全部で {len(jobs)}、済み {len(jobs) - len(todo)}、残り {len(todo)}（並列 {n_jobs}）", flush=True)
    if not todo:
        return folder
    keep_awake()
    warmup()
    times: dict[str, list[float]] = {}
    guess = estimates or {}
    t_start = time.perf_counter()
    done_n = 0

    def remaining() -> float:
        left = 0.0
        for j in todo_left.values():
            c = _cls(j, ps)
            ts = times.get(c)
            left += float(np.mean(ts)) if ts else guess.get(c, 60.0)
        return left / n_jobs

    todo_left = {j.key: j for j in todo}
    gen = Parallel(n_jobs=n_jobs, return_as="generator_unordered", batch_size=1)(
        delayed(run_job)(asdict(j), str(runs)) for j in todo)
    for key, secs in gen:
        j = todo_left.pop(key)
        times.setdefault(_cls(j, ps), []).append(secs)
        done_n += 1
        el = time.perf_counter() - t_start
        print(f"[{done_n}/{len(todo)}] {j.scenario} seed {j.seed:>2} {_short(j)} {secs:6.0f}秒 | "
              f"経過 {_fmt(el)} | 残りの見込み {_fmt(remaining())}", flush=True)
    return folder


def _short(j: Job) -> str:
    ov = {k.split(".", 1)[1]: v for k, v in j.overrides.items() if not k.startswith("population.theta")}
    s = ", ".join(f"{k}={v}" for k, v in ov.items())
    if j.n_vehicles is not None:
        s = (s + ", " if s else "") + f"{j.n_vehicles}台"
    return f"（{s}）" if s else ""


def keep_awake() -> None:
    """Windows で、計算中に PC がスリープしないようにする（画面は消えてよい）。計算が終わると元に戻る。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("計算のあいだ、PC がスリープしないようにしました（ふたを閉じると止まることがあります）", flush=True)
    except Exception:
        pass


def warmup() -> None:
    """numba の関数を先に一度だけコンパイルしておく（並列の各プロセスが同時にコンパイルしないように）。"""
    from .simulate import simulate
    ps = load_params(overrides={"n_days": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sc in ("S2", "S3"):
            simulate(ps, sc, 1, n_vehicles=8)


# ------------------------------------------------------------------ 見積もり


def estimate(n_jobs: int, method: str) -> dict:
    """1日分の計算時間を測り、全部のジョブの時間を見積もる。"""
    from .simulate import build_world, simulate
    ps = load_params()
    base_cfg = yaml.safe_load((CONFIGS / "base.yaml").read_text(encoding="utf-8"))
    sens_cfg = yaml.safe_load((CONFIGS / "sensitivity.yaml").read_text(encoding="utf-8"))
    warmup()
    n_days = int(ps.get("n_days"))
    per_day: dict[tuple[str, str, int], float] = {}

    def measure(sc: str, m: str, nv: int, days: int = 2) -> float:
        key = (sc, m, nv)
        if key not in per_day:
            p = ps.with_overrides({"n_days": days, "dispatch_method": m})
            w = build_world(p, 1)
            t = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                simulate(p, sc, 1, w, nv)
            per_day[key] = (time.perf_counter() - t) / days
            print(f"  {sc} {m} {nv}台：1日 {per_day[key]:.1f}秒", flush=True)
        return per_day[key]

    print("1日分の計算時間を測っています（数分）", flush=True)
    runs = OUTPUTS / "_estimate_dummy"
    out = {}
    for meth in ("tabu", "insertion"):
        groups, jobs = build_plan(ps, base_cfg, sens_cfg, meth, {}, runs)
        total = 0.0
        cls_sec: dict[str, float] = {}
        for j in jobs.values():
            if j.scenario == "S0":
                sec = 1.0
            else:
                m = j.overrides.get("drt.dispatch_method", ps.get("dispatch_method"))
                if j.scenario == "S1":
                    m = ps.get("s1_dispatch_method")
                # 台数は 8 台刻みに丸めて測る（重い台数ほど時間がかかる）
                nv = int(j.n_vehicles)
                nv_m = 8 * round(nv / 8) if nv >= 8 else nv
                sec = measure(j.scenario, m, nv_m) * n_days
            cls_sec[_cls(j, ps)] = sec
            total += sec
        out[meth] = {"seconds_one_core": total, "jobs": len(jobs), "per_class": cls_sec}
    for meth, label in (("tabu", "すべてタブーサーチ（B）"), ("insertion", "感度分析・図7は挿入法（A）")):
        t = out[meth]["seconds_one_core"]
        print(f"{label}：ジョブ {out[meth]['jobs']} 件、1コアで {_fmt(t)}、並列 {n_jobs} で約 {_fmt(t / n_jobs * 1.15)}")
    print("（並列の見込みは、同時に動かすと1つずつ少し遅くなる分として15%を足しています）")
    return out


# ------------------------------------------------------------------ コマンド


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="実験（SPEC 12章）")
    ap.add_argument("what", choices=["run", "estimate", "figures"])
    ap.add_argument("--method", choices=["tabu", "insertion"], default="tabu",
                    help="感度分析と図7の配車：tabu（基本と同じ）か insertion（挿入法だけ。タブーに関わる行を除く）")
    ap.add_argument("--jobs", type=int, default=default_jobs(), help="並列の数")
    ap.add_argument("--only", default="base,sensitivity,fleet", help="回す部分（カンマ区切り）")
    ap.add_argument("--new", action="store_true", help="続きからではなく、新しいフォルダで最初から")
    ap.add_argument("--seeds", type=int, default=None, help="試し：各実験の seed を最初の N 個に減らす")
    ap.add_argument("--folder", default="", help="figures：結果のフォルダ（省略時は最新）")
    ap.add_argument("--days", type=int, default=None, help=argparse.SUPPRESS)   # 動作確認用：日数を減らす
    args = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    if args.what == "estimate":
        estimate(args.jobs, args.method)
        return 0
    if args.what == "run":
        folder = run(args.method, args.jobs, tuple(args.only.split(",")), args.new, args.seeds, days=args.days)
    else:
        folder = Path(args.folder) if args.folder else sorted(OUTPUTS.glob("*_experiment"))[-1]
    from .results import make_all
    make_all(folder)
    print(f"\n出力：{folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
