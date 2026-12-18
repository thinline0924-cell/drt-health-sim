"""drtsim パッケージ。

numba の `cache=True` は、関数ごとのコンパイル結果を __pycache__ に保存し、その関数のファイルが変わったときだけ
作り直す。別のファイルの関数を呼ぶ関数（例：tabu.py の `_ins` が insertion.py の `best_in_vehicle` を呼ぶ）は、
呼ばれる側のファイルが変わっても作り直されず、古い中身のまま動いてしまう（2026-12-18 に見つかった誤り）。
そこで、numba を使うファイルの中身が前回と違えば、保存されたコンパイル結果をすべて消してから使う。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

_PKG = Path(__file__).resolve().parent
_NUMBA_FILES = ("region.py", "drt/schedule.py", "drt/insertion.py", "drt/tabu.py")
_CACHE_DIRS = (_PKG / "__pycache__", _PKG / "drt" / "__pycache__")
if os.environ.get("NUMBA_CACHE_DIR"):     # numba の保存先を変えているときは、そこも消す（監査 F5）
    _CACHE_DIRS = _CACHE_DIRS + tuple(p for p in Path(os.environ["NUMBA_CACHE_DIR"]).rglob("*") if p.is_dir()) \
        + (Path(os.environ["NUMBA_CACHE_DIR"]),)


def numba_source_hash() -> str:
    h = hashlib.sha256()
    for f in _NUMBA_FILES:
        p = _PKG / f
        h.update(f.encode())
        h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()


def purge_stale_numba_cache(cache_dirs=_CACHE_DIRS, digest: str | None = None) -> bool:
    """numba を使うファイルが前回から変わっていれば、保存されたコンパイル結果を消す。消したら真。"""
    digest = digest or numba_source_hash()
    stamp = Path(cache_dirs[0]) / "numba_source.sha256"
    try:
        if stamp.read_text(encoding="ascii").strip() == digest:
            return False
    except OSError:
        pass
    for d in cache_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        for p in list(d.glob("*.nbi")) + list(d.glob("*.nbc")):
            try:
                p.unlink()
            except OSError:
                pass                        # 並列の別の処理が先に消した、など
    try:
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(digest, encoding="ascii")
    except OSError:
        pass
    return True


purge_stale_numba_cache()
