"""P0 乱数の種の管理（SPEC 4.2節）。

master_seed から、用途ごと（region、population、demand、fixed_route、drt）に子の種を作る。
用途の下では、属性ごとにさらに子の種を作る（PLAN 3章2）。
region・population・demand の種はシナリオを受け取らないため、シナリオによらず同じになる（共通乱数法）。
"""
from __future__ import annotations

import zlib

import numpy as np

STREAMS: dict[str, int] = {"region": 0, "population": 1, "demand": 2, "fixed_route": 3, "drt": 4}


def _key(label: str | int) -> int:
    if isinstance(label, int):
        return label
    return zlib.crc32(label.encode("utf-8"))


def stream(master_seed: int, purpose: str, *labels: str | int) -> np.random.Generator:
    """用途 purpose と属性 labels に対応する乱数生成器を返す。"""
    if purpose not in STREAMS:
        raise ValueError(f"用途は {list(STREAMS)} のどれかです: {purpose}")
    key = (STREAMS[purpose], *(_key(x) for x in labels))
    return np.random.default_rng(np.random.SeedSequence(entropy=int(master_seed), spawn_key=key))
