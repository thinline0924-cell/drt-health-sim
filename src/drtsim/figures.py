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


def valley_paths(region, n_points: int = 600) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """図のための谷筋の線。線に沿った長さ s（km）が計算の道のり r と一致するように、向きだけを曲げる。
    曲がり方は描画のためのもので、乱数を使わず幹線の番号から決める（同じ町なら同じ図）。"""
    n = region.n_valleys
    base = np.pi / 2 - 2 * np.pi * np.arange(n) / n + np.deg2rad(20)
    amp = 0.22 * (2 * np.pi / n)
    out = {}
    for v in range(n):
        end = region.valley_end(v)
        L = (end or 0.0) / 1000.0 + 1.5
        s = np.linspace(0.0, L, n_points)
        ds = s[1] - s[0]
        lam = 9.0 + 5.0 * ((v * 0.618) % 1.0)
        phase = 2 * np.pi * ((v * 0.381) % 1.0)
        phi = base[v] + amp * np.sin(2 * np.pi * s / lam + phase) * np.minimum(1.0, s / 3.0)
        x = np.concatenate([[0.0], np.cumsum(np.cos(phi[:-1]) * ds)])
        y = np.concatenate([[0.0], np.cumsum(np.sin(phi[:-1]) * ds)])
        out[v] = (s, x, y)
    return out


def fig_region(region, elderly_per_settlement: np.ndarray | None = None, *, size: str = "paper",
               caption: str = ""):
    """図1 仮想の町（模式図）。谷筋に沿う幹線、川、尾根、集落（面積＝高齢者数）を描く（SPEC 5.4節、14章）。
    幹線の線に沿った長さは計算の道のりと同じ。曲がり・川・尾根は描画のためで、計算には使わない。"""
    from matplotlib.patches import Polygon
    fig, ax = new_figure(size)
    (w, h), scale = SIZES[size]
    fs = plt.rcParams["font.size"]
    ax.set_aspect("equal")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    n = region.n_valleys
    base = np.pi / 2 - 2 * np.pi * np.arange(n) / n + np.deg2rad(20)
    paths = valley_paths(region)
    R = max(32.0, max(float(np.hypot(x, y).max()) for _, x, y in paths.values()) + 4.0)
    ax.add_patch(plt.Circle((0, 0), R, color="#EEF0E6", lw=0, zorder=0))          # 山地
    for v in range(n):                                                             # 尾根
        a = base[v] - np.pi / n
        rr = np.linspace(3.5, R - 2.0, 60)
        ang = a + 0.08 * np.sin(rr / 3.0 + v)
        ax.plot(rr * np.cos(ang), rr * np.sin(ang), ls=(0, (1, 2.5)), color="#B9AE95", lw=0.9, zorder=1)
    for v, (s, x, y) in paths.items():
        if region.valley_end(v) is None:
            continue
        gx, gy = np.gradient(x), np.gradient(y)
        nn = np.hypot(gx, gy)
        nx_, ny_ = -gy / nn, gx / nn
        wv = 1.6
        poly = np.vstack([np.c_[x + nx_ * wv, y + ny_ * wv], np.c_[x - nx_ * wv, y - ny_ * wv][::-1]])
        ax.add_patch(Polygon(poly, closed=True, color="#F8F7F2", lw=0, zorder=1))   # 谷底の平地
        ax.plot(x + nx_ * 0.55, y + ny_ * 0.55, color="#9DB8CF", lw=0.9, zorder=2)  # 川
        ax.plot(x, y, color=INK_2, lw=1.4, zorder=3, solid_capstyle="round")        # 幹線道路
        c, sn = np.cos(base[v]), np.sin(base[v])
        ax.annotate(f"幹線{v + 1}", (x[-1], y[-1]), xytext=(6 * c, 6 * sn), textcoords="offset points",
                    ha="left" if c > 0.3 else ("right" if c < -0.3 else "center"),
                    va="bottom" if sn > 0.3 else ("top" if sn < -0.3 else "center"), fontsize=fs * 0.85, color=INK_2)
    xs, ys = [], []
    for i in range(region.n_settlements):
        s, x, y = paths[int(region.valley[i])]
        k = min(int(np.searchsorted(s, region.r[i] / 1000.0)), len(s) - 1)
        xs.append(x[k]); ys.append(y[k])
    sizes = np.full(len(xs), 14.0 * scale) if elderly_per_settlement is None else _area(elderly_per_settlement, scale)
    ax.scatter(xs, ys, s=sizes, color="white", edgecolor=INK, linewidth=0.8, zorder=4)
    ax.scatter([0], [0], s=80 * scale, marker="s", color=INK, zorder=5)
    ax.annotate("中心部\n役場・診療所・商店・車庫", (0, 0), xytext=(-0.62 * R, 0.62 * R), textcoords="data",
                ha="center", va="center", fontsize=fs * 0.82, color=INK, zorder=6,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=2, shrinkB=4),
                bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=RULE, lw=0.6))
    x0, y0 = -R + 1.0, -R + 1.0                                                    # 縮尺
    ax.plot([x0, x0 + 10], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt")
    ax.text(x0 + 5, y0 + 1.0, "10 km（道のり）", ha="center", va="bottom", fontsize=fs * 0.75, color=INK_2)
    ax.set_xlim(-R - 2, R + 2); ax.set_ylim(-R - 2, R + 2)
    ax.set_title(f"図1　仮想の町（模式図。集落{region.n_settlements}、幹線{region.n_valleys}本）")
    if elderly_per_settlement is not None:
        for cnt in (50, 75, 100):
            ax.scatter([], [], s=_area(cnt, scale), color="white", edgecolor=INK, linewidth=0.8, label=f"{cnt}人")
        ax.legend(title="集落の高齢者数", loc="upper left", bbox_to_anchor=(1.0, 1.0), labelspacing=0.9,
                  title_fontsize=fs * 0.85, alignment="left")
    text = "幹線に沿った長さは計算の道のりと同じ。曲がり・川・尾根は描画のためで、計算には使わない。"
    note(ax, text + ("　" + caption if caption else ""))
    return fig


def fig_tabu_convergence(tabu: dict, speed_m_per_min: float, *, size: str = "paper", caption: str = ""):
    """図10 タブーサーチの収束。横軸は反復（SPI のあと SBR）、縦軸は車両の総移動時間（時間）。
    細い線はその反復の解、太い線はその段階で得た最良の解。"""
    fig, ax = new_figure(size)
    fs = plt.rcParams["font.size"]
    to_h = 1.0 / speed_m_per_min / 60.0
    spi, sbr = tabu["spi"], tabu["sbr"]
    n1 = len(spi["current"])
    x1 = np.arange(n1)
    x2 = np.arange(len(sbr["current"])) + n1 - 1
    color = SCENARIO_COLORS["S2"]
    for x, h in ((x1, spi), (x2, sbr)):
        ax.plot(x, h["best"] * to_h, color=color, linewidth=2.4, zorder=2)
        ax.plot(x, h["current"] * to_h, color=INK, linewidth=0.8, zorder=3)
    ax.axvline(n1 - 1, color=RULE, linewidth=1.0, linestyle=(0, (3, 2)))
    y0 = tabu["start_m"] * to_h
    y1 = tabu["end_m"] * to_h
    lo = min(np.nanmin(spi["current"]), np.nanmin(sbr["current"])) * to_h
    hi = max(np.nanmax(spi["current"]), np.nanmax(sbr["current"])) * to_h
    pad = (hi - lo) * 0.12 + 1e-6
    ax.set_ylim(lo - pad, hi + pad * 1.6)
    ax.annotate(f"挿入法の解 {y0:.1f}時間", (0, y0), xytext=(6, -14), textcoords="offset points",
                fontsize=fs * 0.85, color=INK)
    ax.annotate(f"改善後 {y1:.1f}時間（{(y1 / y0 - 1) * 100:+.1f}%）", (x2[-1], y1), xytext=(-4, 8),
                textcoords="offset points", ha="right", fontsize=fs * 0.85, color=color)
    tr = ax.get_xaxis_transform()
    ax.text((n1 - 1) / 2, 0.97, "SPI（1件を別の車へ）", transform=tr, ha="center", va="top",
            fontsize=fs * 0.85, color=INK_2)
    ax.text(n1 - 1 + (len(x2) - 1) / 2, 0.97, "SBR（2台の間で入れ替え）", transform=tr, ha="center", va="top",
            fontsize=fs * 0.85, color=INK_2)
    ax.plot([], [], color=INK, linewidth=0.8, label="その反復の解（値が変わらない移動も1回と数える）")
    ax.plot([], [], color=color, linewidth=2.4, label="段階の中で最良の解")
    ax.legend(loc="center right", frameon=True, facecolor="white", edgecolor="none")
    ax.set_xlabel("反復の回数（SPI → SBR）")
    ax.set_ylabel("車両の総移動時間（時間）")
    ax.set_title("図10　タブーサーチの収束")
    if caption:
        note(ax, caption)
    return fig


# ------------------------------------------------------------------ 図9 住民像ごとの代表者の4週間

DAY_COLORS = {0: "#F3F1EC", 1: "#CBC5B8", 2: "#2F4B7C"}   # 希望なし、集落内、中心部へ行けた
DAY_FAILED_COLOR = "#D2532F"


def _rep_caption(r: dict) -> str:
    car = {"self_drive": "自分で運転", "family": "家族が送迎", "none": "車なし"}[r["車の利用"]]
    age = r["年齢階級"]
    age = age.replace("以上", "歳以上") if age.endswith("以上") else age + "歳"
    s = (f"{age}、中心部から {r['中心部までの道路距離（km）']:.1f}km、"
         f"バス停まで {r['枝道の長さ（m）']:.0f}m（歩けるのは {r['歩ける距離（m）']:.0f}m まで）、{car}")
    if r["住民像"] == "C" or r["車の利用"] != "self_drive":
        s += "、予約できる" if r["予約できる"] else "、予約できない"
    return s


def fig_representatives(reps, records, *, scenarios=("S0", "S1", "S2", "S3"), size: str = "paper",
                        caption: str = ""):
    """図9 住民像ごとの代表者の4週間。reps は outcomes.representative_table の表、
    records は outcomes.representative_records の表（区分 0 希望なし、1 集落内、2 中心部へ行けた、3 行けなかった）。"""
    (w, _), scale = SIZES[size]
    apply_style(scale)
    fs = plt.rcParams["font.size"]
    order = [p for p in PERSONA_ORDER if p in set(reps["住民像"])]
    n_days = int(records["日"].max())
    fig, axes = plt.subplots(len(order), 1, figsize=(w, 1.75 * len(order) + 0.8))
    axes = np.atleast_1d(axes)
    for ax, p in zip(axes, order):
        r = reps[reps["住民像"] == p].iloc[0].to_dict()
        rec = records[records["住民像"] == p]
        ax.set_xlim(-0.5, n_days + 3.8)
        ax.set_ylim(len(scenarios) - 0.5, -0.5)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for k, sc in enumerate(scenarios):
            codes = rec[rec["シナリオ"] == sc].sort_values("日")["区分"].to_numpy()
            for d, c in enumerate(codes):
                if c == 3:
                    ax.add_patch(plt.Rectangle((d - 0.42, k - 0.36), 0.84, 0.72, facecolor="white",
                                               edgecolor=DAY_FAILED_COLOR, linewidth=0.9))
                    ax.plot([d - 0.25, d + 0.25], [k - 0.2, k + 0.2], color=DAY_FAILED_COLOR, linewidth=0.8)
                    ax.plot([d - 0.25, d + 0.25], [k + 0.2, k - 0.2], color=DAY_FAILED_COLOR, linewidth=0.8)
                else:
                    ax.add_patch(plt.Rectangle((d - 0.42, k - 0.36), 0.84, 0.72, facecolor=DAY_COLORS[int(c)],
                                               edgecolor="none"))
            nc = int(r[f"中心部への外出日数 {sc}"])
            ax.text(n_days + 0.4, k, f"{nc}日", va="center", ha="left", fontsize=fs * 0.85,
                    color=DAY_COLORS[2] if nc else INK_2)
        for wk in range(1, n_days // 7):
            ax.axvline(wk * 7 - 0.5, color=RULE, linewidth=0.8)
        ax.set_yticks(range(len(scenarios)), [SCENARIO_LABELS[s].split(" ")[0] for s in scenarios])
        ax.set_xticks([])
        ax.text(-0.5, -0.62, _rep_caption(r), fontsize=fs * 0.8, color=INK_2, ha="left", va="bottom")
        ax.text(-0.5, -1.25, PERSONA_LABELS[p], fontsize=fs * 0.95, color=PERSONA_COLORS[p], ha="left",
                va="bottom", fontweight="bold")
    axes[0].text(n_days + 0.4, -1.25, "中心部へ\n行けた日数", fontsize=fs * 0.75, color=INK_2, ha="left",
                 va="bottom", linespacing=1.1)
    ax = axes[-1]
    ax.set_xticks([d * 7 + 3 for d in range(n_days // 7)], [f"{d + 1}週目" for d in range(n_days // 7)])
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=DAY_COLORS[0]),
               plt.Rectangle((0, 0), 1, 1, facecolor=DAY_COLORS[1]),
               plt.Rectangle((0, 0), 1, 1, facecolor=DAY_COLORS[2]),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=DAY_FAILED_COLOR)]
    fig.legend(handles, ["外出の希望なし", "集落内の外出", "中心部へ行けた", "中心部へ行けなかった"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.025), handlelength=1.0, columnspacing=1.4)
    fig.suptitle("図9　住民像ごとの代表者の4週間", x=0.01, ha="left", fontweight="bold", fontsize=fs * 1.08)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97), h_pad=2.2)
    if caption:
        note(axes[-1], caption)
    return fig
