"""M10 論文用の図（SPEC 14章）。

すべての図はこのファイルで作る。画面（app）も同じ関数で作った SVG を表示する。
保存は PNG（300dpi）・PDF・SVG。大きさは「論文」「スライド半面」「スライド全面」から選ぶ。
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import logging
import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# ------------------------------------------------------------------ 色（色覚の多様性の検査済み）

INK = "#1F2328"
INK_2 = "#5B6168"
RULE = "#D9D5CC"
GRID = "#ECE9E2"

PERSONA_COLORS = {"A": "#4F6DB8", "B": "#2C8F6A", "C": "#D2532F", "D": "#C9A227"}
PERSONA_LABELS = {"A": "A 車を運転する", "B": "B バス停まで歩ける", "C": "C バス停まで歩けない", "D": "D 家族が送迎する"}
PERSONA_ORDER = ["A", "D", "B", "C"]   # 結果の表と図の並び（車がある人 → ない人）

SCENARIO_COLORS = {"S0": "#8B8F96", "S1": "#8E8130", "S2": "#3B62B5", "S3": "#D2602C"}
SCENARIO_LABELS = {"S0": "S0 現状", "S1": "S1 DRT全面", "S2": "S2 フィーダー型", "S3": "S3 補完型"}

# ------------------------------------------------------------------ 大きさ

SIZES = {                     # (幅, 高さ) インチ, 文字の倍率
    "paper": ((6.3, 4.2), 1.0),        # A4 本文幅 160mm
    "slide_half": ((6.4, 5.0), 1.25),  # 16:9 スライドの半分
    "slide_full": ((12.0, 6.2), 1.45),  # 16:9 スライド全面
}

_FONT_CANDIDATES = ["BIZ UDPGothic", "Yu Gothic", "Meiryo", "Hiragino Sans", "Noto Sans CJK JP",
                    "Noto Sans JP", "IPAexGothic", "IPAGothic", "IPAPGothic"]


def _pick_font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in _FONT_CANDIDATES:
        if cand in names:
            return cand
    return "sans-serif"


FONT = _pick_font()


def apply_style(scale: float = 1.0) -> None:
    base = 9.0 * scale
    plt.rcParams.update({
        "font.family": FONT,
        "font.size": base,
        "axes.titlesize": base * 1.08,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": base,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": base * 0.92,
        "ytick.labelsize": base * 0.92,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": base * 0.92,
        "text.color": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    })


def new_figure(size: str = "paper", **kw):
    (w, h), scale = SIZES[size]
    apply_style(scale)
    return plt.subplots(figsize=(w, h), **kw)


def save(fig, out_base: Path, formats: Iterable[str] = ("png", "pdf", "svg")) -> list[Path]:
    """out_base（拡張子なし）に保存する。PNG は 300dpi。"""
    out_base.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out_base.with_suffix("." + fmt)
        fig.savefig(p, dpi=300 if fmt == "png" else None, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def to_bytes(fig, fmt: str = "svg") -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=300 if fmt == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def note(ax, text: str) -> None:
    """図の下に出典・条件を小さく書く（master_seed・シナリオ・上書き）。"""
    ax.annotate(text, xy=(0, 0), xycoords="figure fraction", xytext=(6, 4), textcoords="offset points",
                fontsize=plt.rcParams["font.size"] * 0.75, color=INK_2, ha="left", va="bottom")


# ------------------------------------------------------------------ 図1 仮想の町の模式図


def _area(count, scale):
    return (0.42 * np.asarray(count, dtype=float)) * scale


def fig_region(region, elderly_per_settlement: np.ndarray | None = None, *, size: str = "paper",
               caption: str = ""):
    """幹線を放射状の直線、集落を点（面積＝高齢者数）で描く（SPEC 5.4節、14章 図1）。"""
    fig, ax = new_figure(size)
    (w, h), scale = SIZES[size]
    fs = plt.rcParams["font.size"]
    ax.set_aspect("equal")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    r_km = region.r / 1000.0
    r_lim = max(30.0, float(np.ceil(r_km.max() / 5) * 5))
    ring_angle = np.deg2rad(-45)
    for ring in (5, 10, 20, 30):
        if ring <= r_lim:
            ax.add_patch(plt.Circle((0, 0), ring, fill=False, ls=(0, (2, 3)), lw=0.7, color=RULE, zorder=0))
            ax.text(ring * np.cos(ring_angle) + 0.6, ring * np.sin(ring_angle) - 0.6, f"{ring} km",
                    fontsize=fs * 0.75, color=INK_2, ha="left", va="top")
    angles = np.pi / 2 - 2 * np.pi * np.arange(region.n_valleys) / region.n_valleys + np.deg2rad(20)
    for v in range(region.n_valleys):
        end = region.valley_end(v)
        if end is None:
            continue
        L = end / 1000.0
        c, s_ = np.cos(angles[v]), np.sin(angles[v])
        ax.plot([0, L * c], [0, L * s_], color=INK_2, lw=1.3, solid_capstyle="round", zorder=1)
        ax.annotate(f"幹線{v + 1}", (L * c, L * s_), xytext=(10 * c, 10 * s_), textcoords="offset points",
                    ha="left" if c > 0.3 else ("right" if c < -0.3 else "center"),
                    va="bottom" if s_ > 0.3 else ("top" if s_ < -0.3 else "center"),
                    fontsize=fs * 0.85, color=INK_2)
    x = r_km * np.cos(angles[region.valley])
    y = r_km * np.sin(angles[region.valley])
    sizes = np.full(len(x), 14.0 * scale) if elderly_per_settlement is None else _area(elderly_per_settlement, scale)
    ax.scatter(x, y, s=sizes, color="#FFFFFF", edgecolor=INK, linewidth=0.8, zorder=3)
    ax.scatter([0], [0], s=70 * scale, marker="s", color=INK, zorder=4)
    ax.annotate("中心部（役場・診療所・商店）", (0, 0), xytext=(-8, 8), textcoords="offset points",
                fontsize=fs * 0.85, ha="right", va="bottom", color=INK, zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
    lim = r_lim + 5
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(f"図1　仮想の町（集落{region.n_settlements}、幹線{region.n_valleys}本）")
    if elderly_per_settlement is not None:
        for n in (50, 75, 100):
            ax.scatter([], [], s=_area(n, scale), color="white", edgecolor=INK, linewidth=0.8, label=f"{n}人")
        ax.legend(title="集落の高齢者数", loc="upper left", bbox_to_anchor=(1.0, 1.0), labelspacing=0.9,
                  title_fontsize=fs * 0.85, alignment="left")
    if caption:
        note(ax, caption)
    return fig
