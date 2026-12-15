"""P0 設定の読み込みと検査（SPEC 4.1節）。

- params.yaml の各項目は value・unit・source・status・range を持つ。
- `get()` は内部単位（距離 m、時刻・時間 分、速さ m/分）に変換した値を返す。
  単位の変換はこのファイルだけで行う（CLAUDE.md）。
"""
from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ValidationError, field_validator

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "params.yaml"

Status = Literal["adopted", "provisional", "assumed", "calibrated", "tbd"]
INVESTIGATING_PREFIX = "調査中"


class ParamError(Exception):
    """パラメータの不備。実行を止める。"""


class ParamEntry(BaseModel):
    value: Any = None
    unit: str
    source: str
    status: Status
    range: Any = None

    @field_validator("source")
    @classmethod
    def _source_not_empty(cls, v: str) -> str:
        if v is None or not str(v).strip():
            raise ValueError("source が空です（出典のない値は作らない）")
        return v


# ------------------------------------------------------------------ 単位の変換

_FACTORS: dict[str, float] = {
    "km": 1000.0,          # km → m
    "km/h": 1000.0 / 60.0,  # km/h → m/分
    "m/s": 60.0,           # m/s → m/分
    "s": 1.0 / 60.0,       # 秒 → 分
    "s/person": 1.0 / 60.0,
}
_NO_CONVERT_KEYS = {"share"}
_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def clock_to_min(text: str) -> float:
    m = _CLOCK_RE.match(str(text).strip())
    if not m:
        raise ParamError(f"時刻は 'HH:MM' で書いてください: {text!r}")
    return float(int(m.group(1)) * 60 + int(m.group(2)))


def min_to_clock(minutes: float) -> str:
    total = int(round(minutes))
    return f"{total // 60:02d}:{total % 60:02d}"


def to_internal(value: Any, unit: str) -> Any:
    """値を内部単位に変換する。辞書・リストは中身ごとに変換する。"""
    if value is None:
        return None
    if unit == "clock":
        if isinstance(value, list):
            return [clock_to_min(v) for v in value]
        return clock_to_min(value)
    factor = _FACTORS.get(unit)
    if factor is None:
        return value
    return _scale(value, factor)


def _scale(value: Any, factor: float) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, dict):
        return {k: (v if k in _NO_CONVERT_KEYS else _scale(v, factor)) for k, v in value.items()}
    if isinstance(value, list):
        return [_scale(v, factor) for v in value]
    return float(value) * factor


def _normalize_none(value: Any) -> Any:
    """YAML の文字列 "none" は null と同じに扱う（PLAN 3章10）。"""
    if isinstance(value, str) and value.strip().lower() == "none":
        return None
    return value


# ------------------------------------------------------------------ 本体


class Params:
    """読み込んだパラメータ一式。`get(name)` で内部単位の値を返す。"""

    def __init__(self, raw: dict[str, Any], path: Path, overrides: dict[str, Any] | None = None) -> None:
        self.path = path
        self.meta: dict[str, Any] = raw.get("meta", {}) or {}
        self.entries: dict[str, ParamEntry] = {}   # "section.name" → 項目
        self.short: dict[str, str] = {}            # "name" → "section.name"
        self.warnings: list[str] = []
        self.overrides: dict[str, Any] = {}
        for section, items in raw.items():
            if section == "meta" or not isinstance(items, dict):
                continue
            for name, body in items.items():
                full = f"{section}.{name}"
                try:
                    entry = ParamEntry(**body)
                except (ValidationError, TypeError) as exc:
                    raise ParamError(f"{full}: {exc}") from exc
                self.entries[full] = entry
                if name in self.short:
                    raise ParamError(f"名前が重複しています: {name}")
                self.short[name] = full
                if entry.status == "assumed" and entry.range is None:
                    self.warnings.append(f"{full}: status が assumed ですが range がありません")
        for key, val in (overrides or {}).items():
            self._apply_override(key, val)

    # -------------------------------------------------- 引く
    def full_name(self, name: str) -> str:
        if name in self.entries:
            return name
        if name in self.short:
            return self.short[name]
        raise ParamError(f"そのパラメータはありません: {name}")

    def entry(self, name: str) -> ParamEntry:
        return self.entries[self.full_name(name)]

    def raw(self, name: str) -> Any:
        """yaml の単位のままの値（上書き後）。"""
        return _normalize_none(self.entry(name).value)

    def get(self, name: str) -> Any:
        """内部単位の値。value が null の tbd を使うとエラー。"""
        full = self.full_name(name)
        e = self.entries[full]
        value = _normalize_none(e.value)
        if e.status == "tbd":
            if e.value is None:
                raise ParamError(f"{full} は未定（tbd）で値がありません")
            msg = f"{full}: 未定（tbd）の仮の値を使っています"
            if msg not in self.warnings:
                self.warnings.append(msg)
        return copy.deepcopy(to_internal(value, e.unit))

    __getitem__ = get

    # -------------------------------------------------- 上書き
    def _apply_override(self, key: str, val: Any) -> None:
        full = self.full_name(key)
        e = self.entries[full]
        if isinstance(val, str) and isinstance(e.range, dict) and val in e.range:
            new_value = copy.deepcopy(e.range[val])   # 例：car_shares: national
        else:
            new_value = val
        self.entries[full] = e.model_copy(update={"value": new_value})
        self.overrides[full] = val

    def with_overrides(self, overrides: dict[str, Any]) -> "Params":
        merged = dict(self.overrides)
        merged.update({self.full_name(k): v for k, v in overrides.items()})
        return load_params(self.path, merged)

    # -------------------------------------------------- 一覧
    def rows(self) -> list[dict[str, Any]]:
        out = []
        for full, e in self.entries.items():
            section, name = full.split(".", 1)
            out.append({
                "section": section, "name": name, "value": e.value, "unit": e.unit,
                "status": e.status, "range": e.range, "source": e.source,
                "investigating": str(e.source).startswith(INVESTIGATING_PREFIX),
                "overridden": full in self.overrides,
            })
        return out

    def under_investigation(self) -> list[dict[str, Any]]:
        return [r for r in self.rows() if r["investigating"]]

    def limitations(self) -> list[dict[str, Any]]:
        """論文の限界の節に使う一覧：出典が「調査中」か、status が assumed（SPEC 4.1節）。"""
        return [r for r in self.rows() if r["investigating"] or r["status"] == "assumed"]

    def used_dict(self) -> dict[str, Any]:
        """出力フォルダの params_used.yaml に書く中身。"""
        out: dict[str, Any] = {"meta": dict(self.meta)}
        for full, e in self.entries.items():
            section, name = full.split(".", 1)
            out.setdefault(section, {})[name] = e.model_dump()
        out["_run"] = {"overrides": dict(self.overrides), "warnings": list(self.warnings)}
        return out

    def dump_used(self, path: Path) -> None:
        path.write_text(yaml.safe_dump(self.used_dict(), allow_unicode=True, sort_keys=False), encoding="utf-8")


def load_params(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Params:
    path = Path(path) if path else DEFAULT_PATH
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ParamError(f"params.yaml が見つかりません: {path}") from exc
    if not isinstance(raw, dict):
        raise ParamError("params.yaml の形が正しくありません")
    return Params(raw, path, overrides)


def write_back_values(values: dict[str, float], path: str | Path | None = None) -> None:
    """params.yaml の value の行だけを書き換える（コメントと並びは残す）。

    キャリブレーションの結果（theta_mean、theta_conc）を書き戻すのに使う。
    """
    path = Path(path) if path else DEFAULT_PATH
    text = path.read_text(encoding="utf-8")
    for name, val in values.items():
        pattern = re.compile(rf"(^  {re.escape(name)}:\n(?:    #.*\n)*    value: )([^\n#]*?)(\s*(#.*)?)$", re.M)
        text, n = pattern.subn(lambda m: f"{m.group(1)}{val}{m.group(3)}", text, count=1)
        if n != 1:
            raise ParamError(f"params.yaml で {name} の value の行が見つかりません")
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ コマンド


def _fmt(v: Any) -> str:
    s = str(v)
    return s if len(s) <= 48 else s[:45] + "..."


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="params.yaml の一覧")
    ap.add_argument("--list", action="store_true", help="値・単位・状態・出典の一覧")
    ap.add_argument("--investigating", action="store_true", help="出典が「調査中」のパラメータの一覧")
    ap.add_argument("--limitations", action="store_true", help="出典が「調査中」または status が assumed の一覧（論文の限界の節）")
    ap.add_argument("--path", default=None)
    args = ap.parse_args(argv)
    ps = load_params(args.path)
    if args.limitations:
        rows = ps.limitations()
    elif args.investigating:
        rows = ps.under_investigation()
    else:
        rows = ps.rows()
    for r in rows:
        print(f"{r['section']:<12} {r['name']:<26} {_fmt(r['value']):<50} {r['unit']:<20} {r['status']:<11} {r['source']}")
    if ps.warnings:
        print("\n警告：", file=sys.stderr)
        for w in ps.warnings:
            print("  " + w, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
