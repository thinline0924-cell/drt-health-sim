"""M8 歩数・閉じこもり・医療費（SPEC 11章）。後処理。

交通の計算（simulate.py まで）とは混ぜない。外出の記録（success など）だけを読む。
歩数（11.1節）、指標（11.2節）、医療費（11.3節）。
"""
from __future__ import annotations

import numpy as np

DAYS_PER_YEAR = 365
PUBLIC_MODES = ("bus", "drt", "bus+drt")   # access_baseline = mean_s0_bus で徒歩の平均を引く手段

BIN_ORDER = ["daily", "every_2_3_days", "weekly", "rarely"]
BIN_LABELS = {"daily": "毎日1回以上", "every_2_3_days": "2〜3日に1回", "weekly": "週1回程度", "rarely": "ほとんどない"}
CLOSED_IN_DAYS = 4   # 28日で外出日が4日未満（週1回未満）を閉じこもりとする（SPEC 3章）


def outing_days(success: np.ndarray) -> np.ndarray:
    """住民ごとの外出日数（1日に外出は最大1回なので、成立した日の数）。"""
    return success.sum(axis=1)


def center_days(success: np.ndarray, center: np.ndarray) -> np.ndarray:
    """中心部への外出日数（中心部への外出が成立した日。SPEC 11.2節、第8版の副指標）。"""
    return (success & center).sum(axis=1)


def closed_in(n_days_out: np.ndarray) -> np.ndarray:
    return n_days_out < CLOSED_IN_DAYS


def weekly_outings(n_days_out: np.ndarray, n_days: int = 28) -> np.ndarray:
    return n_days_out / (n_days / 7.0)


def frequency_bin(n: np.ndarray, thresholds: dict[str, int]) -> np.ndarray:
    out = np.full(len(n), "rarely", dtype=object)
    out[n >= thresholds["weekly"]] = "weekly"
    out[n >= thresholds["every_2_3_days"]] = "every_2_3_days"
    out[n >= thresholds["daily"]] = "daily"
    return out


def frequency_shares(n: np.ndarray, thresholds: dict[str, int]) -> dict[str, float]:
    b = frequency_bin(np.asarray(n), thresholds)
    return {k: float(np.mean(b == k)) for k in BIN_ORDER}


# ------------------------------------------------------------------ 歩数（SPEC 11.1節）


def walk_steps(walk_m: np.ndarray, walk_speed: np.ndarray, steps_per_min: float) -> np.ndarray:
    """徒歩の歩数 = 徒歩の往復距離 ÷ 歩く速さ（m/分）× steps_per_min。walk_m は（住民, 日）、walk_speed は住民ごと。"""
    return walk_m / walk_speed[:, None] * steps_per_min


def mean_bus_walk_steps(success: np.ndarray, mode: np.ndarray, walk_m: np.ndarray, walk_speed: np.ndarray,
                        steps_per_min: float, bus_code: int) -> float:
    """W̄_steps：S0 で bus を使って外出した日の徒歩の歩数の平均（access_baseline = mean_s0_bus 用）。"""
    sel = success & (mode == bus_code)
    if not sel.any():
        return 0.0
    return float(walk_steps(walk_m, walk_speed, steps_per_min)[sel].mean())


def daily_steps(success: np.ndarray, mode: np.ndarray, walk_m: np.ndarray, walk_speed: np.ndarray,
                persona: np.ndarray, *, steps_out: float, steps_nonout: float, steps_per_min: float,
                public_codes: tuple[int, ...] = (), access_baseline: str = "zero", w_bar: float = 0.0,
                steps_out_persona_c: float | None = None, target: np.ndarray | None = None,
                steps_out_target: float | None = None) -> np.ndarray:
    """住民 × 日の歩数（SPEC 11.1節）。

    外出日でない日は steps_nonout。外出日は steps_out ＋ 徒歩の歩数（徒歩があるのはバスの日だけ）。
    access_baseline = mean_s0_bus のときは、公共交通の日だけ w_bar を引く。
    steps_out_persona_c が数値なら、住民像Cの外出日はすべてその歩数（徒歩の加減はしない）。
    steps_out_target が数値なら、target（住民ごとの印：DRT の対象になる、枝道を歩けない住民像C・D）の外出日は
    すべてその歩数（12/18 監査 C1。歩けない人がドアツードアで出かけた日に 7,000歩は多すぎるため）。
    """
    ws = walk_steps(walk_m, walk_speed, steps_per_min)
    out = steps_out + ws
    if access_baseline == "mean_s0_bus":
        pub = np.isin(mode, public_codes)
        out = np.where(pub, out - w_bar, out)
    elif access_baseline != "zero":
        raise ValueError(f"access_baseline は zero か mean_s0_bus です：{access_baseline}")
    if steps_out_persona_c is not None:
        out = np.where((persona == "C")[:, None], float(steps_out_persona_c), out)
    if steps_out_target is not None and target is not None:
        out = np.where(np.asarray(target)[:, None], float(steps_out_target), out)
    return np.where(success, out, float(steps_nonout))


def drt_target(pop) -> np.ndarray:
    """DRT の対象になる人（住民ごと）：枝道を歩ける距離より長く、車を運転しない人（住民像C・D）。登録の有無によらない。"""
    return (pop.spur > pop.max_walk) & np.isin(pop.persona, ["C", "D"])


def steps_from_params(ps, o, pop, mode_names: list[str], w_bar: float = 0.0,
                      steps_out_target: float | str | None = "params") -> np.ndarray:
    """params の値で daily_steps を呼ぶ。o は simulate.Outings、mode_names は simulate.MODES。
    steps_out_target を渡すと、params の steps_out_drt_target の代わりにその値を使う（None は使わない）。"""
    c = ps.get("steps_out_persona_c")
    c = None if c in (None, "none") else float(c)
    t = ps.get("steps_out_drt_target") if steps_out_target == "params" else steps_out_target
    t = None if t in (None, "none") else float(t)
    return daily_steps(o.success, o.mode, o.walk_m, pop.walk_speed, pop.persona,
                       steps_out=float(ps.get("steps_out")), steps_nonout=float(ps.get("steps_nonout")),
                       steps_per_min=float(ps.get("steps_per_min")),
                       public_codes=tuple(mode_names.index(m) for m in PUBLIC_MODES),
                       access_baseline=ps.get("access_baseline"), w_bar=w_bar, steps_out_persona_c=c,
                       target=drt_target(pop) if t is not None else None, steps_out_target=t)


# ------------------------------------------------------------------ 医療費（SPEC 11.2〜11.3節）


def yearly_saving(s_x: np.ndarray, s_0: np.ndarray, coef: float) -> np.ndarray:
    """1人あたり年間医療費抑制額（円）=（s_i(X) − s_i(S0)）× 係数 × 365。s は1日あたり平均歩数。"""
    return (np.asarray(s_x) - np.asarray(s_0)) * coef * DAYS_PER_YEAR


def coefficients(ps) -> list[tuple[str, float]]:
    """係数4通り（基本2つ、下限2つ）。二つの系統は足し合わせない。"""
    return [("基本", float(c)) for c in ps.get("med_coef_base")] + [("下限", float(c)) for c in ps.get("med_coef_lower")]


def escaped_and_became(n_0: np.ndarray, n_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """閉じこもりから抜け出した人（S0 で閉じこもり、X でそうでない）と、閉じこもりになった人の印。"""
    c0, cx = closed_in(n_0), closed_in(n_x)
    return c0 & ~cx, ~c0 & cx


# ------------------------------------------------------------------ 代表者（SPEC 6.3節）


def pick_representative(ids: np.ndarray, n_out_s0: np.ndarray, road_m: np.ndarray) -> int:
    """住民像の中から代表者を1人選ぶ。ids はその住民像の住民ID（候補）。
    S0 の28日の外出日数が中央値に最も近い人。同じなら中心部からの道路距離が中央値に近い人、さらに同じならIDの小さい人。"""
    ids = np.asarray(ids)
    if len(ids) == 0:
        raise ValueError("候補がいません")
    n = n_out_s0[ids].astype(float)
    r = road_m[ids].astype(float)
    key = np.lexsort((ids, np.abs(r - np.median(r)), np.abs(n - np.median(n))))
    return int(ids[key[0]])
