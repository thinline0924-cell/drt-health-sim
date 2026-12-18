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


def _textwidth(s: str) -> float:
    """全角を1、半角を0.55 と数えた文字の幅。"""
    return sum(0.55 if ord(c) < 0x2E80 else 1.0 for c in s)


def _cut_at(s: str, width: int) -> int:
    """幅 width に収まる最後の位置（なるべく「、」「。」の後ろで切る）。"""
    w, last, best = 0.0, 0, 0
    for i, c in enumerate(s):
        w += 0.55 if ord(c) < 0x2E80 else 1.0
        if w > width:
            break
        last = i + 1
        if c in "、。，）)":
            best = i + 1
    return best if best > last * 0.6 else max(1, last)


def note(ax, text: str) -> None:
    """図の下に出典・条件を小さく書く（master_seed・シナリオ・上書き）。
    軸の目盛りや見出しと重ならないよう、書いた行数の分だけ図の下の余白を広げる。"""
    fs = plt.rcParams["font.size"] * 0.75
    fig = ax.figure
    width = max(20, int(fig.get_figwidth() * 72 / fs * 0.95))    # 1行に入る全角の文字数のめやす
    lines = []
    for ln in text.split("\n"):
        while _textwidth(ln) > width:
            cut = _cut_at(ln, width)
            lines.append(ln[:cut])
            ln = ln[cut:]
        lines.append(ln)
    text = "\n".join(lines)
    need = (text.count("\n") + 1) * fs * 1.3 / 72 / fig.get_figheight()
    fig.subplots_adjust(bottom=min(0.45, fig.subplotpars.bottom + need))
    ax.annotate(text, xy=(0, 0), xycoords="figure fraction", xytext=(6, 4), textcoords="offset points",
                fontsize=fs, color=INK_2, ha="left", va="bottom")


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


# ------------------------------------------------------------------ 実験の図（図3〜8、11）
# 入力は results.py の run_summary（1行1実行）と、そこから作った表。点は seed の平均、線は 2.5%〜97.5% 点。

GROUP_LABEL = {"A": "A 車を\n運転する", "D": "D 家族が\n送迎する", "B": "B バス停まで\n歩ける", "C": "C バス停まで\n歩けない",
               "計": "全体"}


def _ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    return float(x.mean()), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def _dot_panel(ax, base, col_of, groups, scenarios, scale=1.0, fmt="{:.1f}"):
    """住民像（横）× シナリオ（色）の点と区間。"""
    width = 0.72
    off = np.linspace(-width / 2, width / 2, len(scenarios))
    fs = plt.rcParams["font.size"]
    for i, g in enumerate(groups):
        for k, sc in enumerate(scenarios):
            d = base[base["シナリオ"] == sc]
            if d.empty:
                continue
            m, lo, hi = _ci(d[col_of(g)] * scale)
            x = i + off[k]
            ax.plot([x, x], [lo, hi], color=SCENARIO_COLORS[sc], linewidth=1.4, solid_capstyle="butt")
            ax.plot(x, m, "o", color=SCENARIO_COLORS[sc], markersize=4.2, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xticks(range(len(groups)), [GROUP_LABEL[g] for g in groups])
    ax.grid(axis="x", visible=False)
    for i in range(1, len(groups)):
        ax.axvline(i - 0.5, color=GRID, linewidth=0.8)


def _scenario_legend(ax, scenarios, loc="upper left", **kw):
    for sc in scenarios:
        ax.plot([], [], "o", color=SCENARIO_COLORS[sc], label=SCENARIO_LABELS[sc], markersize=4.5)
    ax.legend(loc=loc, ncol=len(scenarios), handletextpad=0.3, columnspacing=1.0, **kw)


def fig_closed_in(base, *, size="paper", caption=""):
    """図3 閉じこもりの人の割合（上）と、中心部への週あたり外出日数（下）。住民像別、S0〜S3。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(w, h * 1.55), sharex=True)
    groups = PERSONA_ORDER + ["計"]
    scs = [s for s in ["S0", "S1", "S2", "S3"] if s in set(base["シナリオ"])]
    _dot_panel(a1, base, lambda g: "閉じこもりの割合" if g == "計" else f"閉じこもりの割合_{g}", groups, scs, 100)
    _dot_panel(a2, base, lambda g: "中心部への週あたり外出日数" if g == "計" else f"中心部への週あたり外出日数_{g}",
               groups, scs)
    a1.set_ylabel("閉じこもりの人の割合（%）")
    a2.set_ylabel("中心部への外出（日/週）")
    a1.set_ylim(bottom=0)
    a2.set_ylim(bottom=0)
    _scenario_legend(a1, scs, loc="lower left", bbox_to_anchor=(0, 1.0))
    a1.set_title("図3　閉じこもりの人の割合と、中心部へ行けた日数", pad=24)
    fig.tight_layout()
    if caption:
        note(a2, caption)
    return fig


def fig_closed_in_diff(base, *, size="paper", caption=""):
    """図3b 閉じこもりの人の割合の、同じ町（同じ seed）の S0 との差。住民像別と全体、S1〜S3。
    点は町の平均、線は町ごとの差の 2.5〜97.5% 点。0 より下なら閉じこもりが減った。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, ax = plt.subplots(figsize=(w, h * 1.05))
    groups = PERSONA_ORDER + ["計"]
    scs = [s for s in ["S1", "S2", "S3"] if s in set(base["シナリオ"])]
    col = lambda g: "閉じこもりの割合の変化" if g == "計" else f"閉じこもりの割合の変化_{g}"
    _dot_panel(ax, base, col, groups, scs, 100)
    ax.axhline(0, color=INK, linewidth=0.9, zorder=1.5)
    fs = plt.rcParams["font.size"]
    width = 0.72
    off = np.linspace(-width / 2, width / 2, len(scs))
    lo_y = ax.get_ylim()[0]
    for i, g in enumerate(groups):          # 何町で減ったか（差が0より小さい町の数／町の数）
        for k, sc in enumerate(scs):
            d = base[base["シナリオ"] == sc][col(g)].dropna()
            if len(d):
                ax.text(i + off[k], lo_y, f"{int((d < 0).sum())}\n/{len(d)}", ha="center", va="bottom",
                        fontsize=fs * 0.55, color=SCENARIO_COLORS[sc], linespacing=0.9)
    ax.set_ylim(lo_y - (ax.get_ylim()[1] - lo_y) * 0.12, ax.get_ylim()[1])
    ax.set_ylabel("S0 との差（ポイント）")
    _scenario_legend(ax, scs, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title("図3b　閉じこもりの人の割合の、S0（DRTなし）との差", pad=24)
    fig.tight_layout()
    cap = "同じ町（同じ master_seed）どうしの差。下の数字は減った町の数／町の数"
    note(ax, f"{caption}。{cap}" if caption else cap)
    return fig


def fig_outing_gain(base, *, size="paper", caption=""):
    """図3c 外出の機会の増え方（研究の主な指標、12/18）。同じ町（同じ seed）の S0 との差。
    上：1人あたりの週の外出日数の増え方、下：町全体で1年に増える外出の日数。住民像別と全体、S1〜S3。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(w, h * 1.55), sharex=True)
    groups = PERSONA_ORDER + ["計"]
    scs = [s for s in ["S1", "S2", "S3"] if s in set(base["シナリオ"])]
    c1 = lambda g: "週あたり外出日数の変化" if g == "計" else f"週あたり外出日数の変化_{g}"
    c2 = lambda g: "外出日数の増加（町全体、日/年）" if g == "計" else f"外出日数の増加_{g}（町全体、日/年）"
    _dot_panel(a1, base, c1, groups, scs, 1.0)
    _dot_panel(a2, base, c2, groups, scs, 1.0)
    for ax in (a1, a2):
        ax.axhline(0, color=INK, linewidth=0.9, zorder=1.5)
    a2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a1.set_ylabel("1人あたり（日/週）")
    a2.set_ylabel("町全体（日/年）")
    _scenario_legend(a1, scs, loc="lower left", bbox_to_anchor=(0, 1.0))
    a1.set_title("図3c　外出の機会の増え方（S0 との差）", pad=24)
    fig.tight_layout()
    cap = "同じ町（同じ master_seed）どうしの差。外出は中心部とそれ以外への外出の合計"
    note(a2, f"{caption}\n{cap}" if caption else cap)
    return fig


def fig_escaped(base, *, size="paper", caption=""):
    """図4 閉じこもりから抜け出した人数（上向き）と、閉じこもりになった人数（下向き）。住民像で積み上げる。"""
    fig, ax = new_figure(size)
    scs = [s for s in ["S1", "S2", "S3"] if s in set(base["シナリオ"])]
    x = np.arange(len(scs))
    fs = plt.rcParams["font.size"]
    up = np.zeros(len(scs))
    dn = np.zeros(len(scs))
    for p in PERSONA_ORDER:
        e = np.array([base[base["シナリオ"] == s][f"抜け出した人数_{p}"].mean() for s in scs])
        b = np.array([base[base["シナリオ"] == s][f"なった人数_{p}"].mean() for s in scs])
        ax.bar(x, e, 0.52, bottom=up, color=PERSONA_COLORS[p], label=PERSONA_LABELS[p], edgecolor="white", linewidth=0.5)
        ax.bar(x, -b, 0.52, bottom=-dn, color=PERSONA_COLORS[p], edgecolor="white", linewidth=0.5, alpha=0.55)
        up += e
        dn += b
    top = 1.0
    for i, s in enumerate(scs):
        d = base[base["シナリオ"] == s]
        m, lo, hi = _ci(d["閉じこもりから抜け出した人数"])
        xw = i + 0.34
        ax.plot([xw, xw], [lo, hi], color=INK_2, linewidth=0.9)
        ax.plot([xw - 0.03, xw + 0.03], [lo, lo], color=INK_2, linewidth=0.9)
        ax.plot([xw - 0.03, xw + 0.03], [hi, hi], color=INK_2, linewidth=0.9)
        ax.text(xw + 0.05, up[i], f"{up[i]:.1f}人", va="center", ha="left", fontsize=fs * 0.85)
        if dn[i] > 0.05:
            ax.text(i + 0.3, -dn[i], f"−{dn[i]:.1f}人", va="center", ha="left", fontsize=fs * 0.85, color=INK_2)
        top = max(top, hi, up[i])
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, [SCENARIO_LABELS[s] for s in scs])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("人数（上：抜け出した、下：なった）")
    ax.legend(loc="upper left", ncol=2, fontsize=fs * 0.8)
    ax.set_xlim(-0.5, len(scs) - 0.2)
    ax.set_ylim(min(-1, -dn.max() * 1.4), top * 1.45)
    ax.set_title("図4　閉じこもりから抜け出した人数と、閉じこもりになった人数")
    if caption:
        note(ax, caption)
    return fig


def fig_saving_dist(per_agent, *, size="paper", caption=""):
    """図5 1人あたり年間医療費抑制額の分布（住民像別、係数0.065）。per_agent は（住民像, シナリオ, 額）の表。"""
    fig, ax = new_figure(size)
    scs = [s for s in ["S1", "S2", "S3"] if s in set(per_agent["シナリオ"])]
    width = 0.62
    off = np.linspace(-width / 2, width / 2, len(scs)) if len(scs) > 1 else [0.0]
    for i, p in enumerate(PERSONA_ORDER):
        for k, sc in enumerate(scs):
            v = per_agent[(per_agent["住民像"] == p) & (per_agent["シナリオ"] == sc)]["額"].to_numpy() / 1e4
            if len(v) == 0:
                continue
            q = np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9])
            x = i + off[k]
            c = SCENARIO_COLORS[sc]
            ax.plot([x, x], [q[0], q[4]], color=c, linewidth=0.9)
            ax.add_patch(plt.Rectangle((x - 0.07, q[1]), 0.14, max(q[3] - q[1], 1e-3), facecolor=c, edgecolor="none",
                                       alpha=0.85))
            ax.plot(x, v.mean(), "D", color="white", markeredgecolor=INK, markersize=3.6, markeredgewidth=0.7)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(len(PERSONA_ORDER)), [GROUP_LABEL[p] for p in PERSONA_ORDER])
    ax.grid(axis="x", visible=False)
    for i in range(1, len(PERSONA_ORDER)):
        ax.axvline(i - 0.5, color=GRID, linewidth=0.8)
    ax.set_ylabel("1人あたり年間医療費抑制額（万円）")
    for sc in scs:
        ax.plot([], [], "s", color=SCENARIO_COLORS[sc], label=SCENARIO_LABELS[sc])
    ax.plot([], [], "D", color="white", markeredgecolor=INK, label="平均")
    ax.legend(loc="upper left", ncol=4, handletextpad=0.3, columnspacing=1.0)
    ax.set_title("図5　1人あたり年間医療費抑制額の分布（係数0.065）")
    if caption:
        note(ax, caption + "。箱は25〜75%、線は10〜90%")
    return fig


def fig_town_saving(base, coefs, *, size="paper", caption=""):
    """図6 町全体の年間医療費抑制額。係数4通り × S1〜S3。基本の係数と下限の係数は桁が違うため2段に分ける。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, axes = plt.subplots(1, 2, figsize=(w, h), gridspec_kw={"width_ratios": [1, 1]})
    scs = [s for s in ["S1", "S2", "S3"] if s in set(base["シナリオ"])]
    fs = plt.rcParams["font.size"]
    for ax, kind in zip(axes, ["基本", "下限"]):
        cs = [c for k, c in coefs if k == kind]
        width = 0.8 / len(scs)
        for k, sc in enumerate(scs):
            d = base[base["シナリオ"] == sc]
            for i, c in enumerate(cs):
                m, lo, hi = _ci(d[f"医療費抑制額_{c}_計"] / 1e4)
                x = i + (k - (len(scs) - 1) / 2) * width
                ax.bar(x, m, width * 0.9, color=SCENARIO_COLORS[sc], label=SCENARIO_LABELS[sc] if i == 0 else None)
                ax.plot([x, x], [lo, hi], color=INK, linewidth=0.8)
                ax.text(x, max(hi, m) + 0.01 * abs(ax.get_ylim()[1]), f"{m:,.0f}", ha="center", va="bottom",
                        fontsize=fs * 0.7)
        ax.set_xticks(range(len(cs)), [f"係数 {c}" for c in cs])
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ax.set_title(f"{kind}の係数", fontsize=fs, loc="left", fontweight="normal", color=INK_2)
        ax.margins(y=0.15)
    axes[0].set_ylabel("町全体の年間医療費抑制額（万円）")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, fontsize=fs * 0.82,
               bbox_to_anchor=(0.99, 1.0))   # 棒と数字に重ならないよう、見出しの横に1行で
    fig.suptitle("図6　町全体の年間医療費抑制額", x=0.01, ha="left", fontweight="bold", fontsize=fs * 1.08)
    fig.tight_layout()
    if caption:
        note(axes[0], caption)
    return fig


def fig_fleet(ft, n_auto, *, size="paper", caption=""):
    """図7 DRT の台数と、予約の成立率（上）・閉じこもりの割合（下）。S2・S3。auto の台数に縦線。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(w, h * 1.45), sharex=True)
    fs = plt.rcParams["font.size"]
    for sc in ["S2", "S3"]:
        d = ft[ft["シナリオ"] == sc].sort_values("台数")
        if d.empty:
            continue
        c = SCENARIO_COLORS[sc]
        low = "閉じこもりの割合の変化_C" if "閉じこもりの割合の変化_C" in d and d["閉じこもりの割合の変化_C"].notna().any() \
            else "閉じこもりの割合_C"
        for ax, col, sc_ in ((a1, "成立率", 100), (a2, low, 100)):
            ax.fill_between(d["台数"], d[col + "_lo"] * sc_, d[col + "_hi"] * sc_, color=c, alpha=0.15, linewidth=0)
            ax.plot(d["台数"], d[col] * sc_, "-o", color=c, markersize=3, linewidth=1.4, label=SCENARIO_LABELS[sc])
    for ax in (a1, a2):
        ax.axvline(n_auto, color=INK_2, linewidth=0.9, linestyle=(0, (3, 2)))
    a1.text(n_auto, 0.04, f" 基本の台数 {n_auto}台", transform=a1.get_xaxis_transform(), va="bottom", ha="left",
            fontsize=fs * 0.82, color=INK_2)
    a1.set_ylabel("予約の成立率（%）")
    a1.set_ylim(0, 102)
    if "閉じこもりの割合の変化_C" in ft and ft["閉じこもりの割合の変化_C"].notna().any():
        a2.axhline(0, color=INK, linewidth=0.9, zorder=1.5)
        a2.set_ylabel("住民像C の閉じこもり\n（S0 との差、ポイント）", linespacing=1.4)
    else:
        a2.set_ylabel("住民像Cの閉じこもりの割合（%）")
    a2.set_xlabel("DRT の台数")
    a1.legend(loc="lower right")
    a1.set_title("図7　DRT の台数と、予約の成立率・閉じこもりの減り方")
    fig.tight_layout()
    if caption:
        note(a2, caption)
    return fig


def fig_tornado(st, scenario, *, size="paper", caption="", number="8"):
    """図8 感度分析のトルネード図。左：閉じこもりの割合の変化、右：町全体の医療費抑制額。
    棒は基本値からのずれ（下限側・上限側）。並びは医療費の振れ幅の大きい順。"""
    d = st[st["シナリオ"] == scenario]
    base = d[d["設定"] == "base10"]
    if base.empty:
        return None
    b_ci = float(base["閉じこもりの割合の変化（ポイント）"].iloc[0])
    b_sv = float(base["町全体の医療費抑制額（万円/年）"].iloc[0])
    rows = []
    for p, g in d[d["設定"] != "base10"].groupby("パラメータ", sort=False):
        ref = list(g["参考"]) if "参考" in g else [False] * len(g)
        rows.append({"param": p, "labels": [f"{v}※" if r else str(v) for v, r in zip(g["値"], ref)],
                     "ci": list(g["閉じこもりの割合の変化（ポイント）"] - b_ci),
                     "sv": list(g["町全体の医療費抑制額（万円/年）"] - b_sv)})
    # 並びは参考（※）でない値の振れ幅で決める（キャリブレーションが合わない値で順位を決めない、監査 M7）
    rows.sort(key=lambda r: max([abs(v) for v, lab in zip(r["sv"], r["labels"]) if not lab.endswith("※")] or [0.0]))
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, axes = plt.subplots(1, 2, figsize=(w, max(h, 0.26 * len(rows) + 1.2)), sharey=True)
    fs = plt.rcParams["font.size"]
    y = np.arange(len(rows))
    for ax, key, base_v, unit in ((axes[0], "ci", b_ci, "ポイント"), (axes[1], "sv", b_sv, "万円/年")):
        vals = np.array([v for r in rows for v in r[key]], float)
        span = float(np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1.0
        span = span if span > 0 else 1.0
        for i, r in enumerate(rows):
            n_v = len(r[key])
            for j, (v, lab) in enumerate(zip(r[key], r["labels"])):
                if not np.isfinite(v):
                    continue
                col = TORNADO_COLORS[j]
                yy = i if n_v == 1 else i + (j - 0.5) * 0.36
                ref_bar = lab.endswith("※")          # 参考の値は斜線で区別する
                ax.barh(yy, v, 0.34 if n_v > 1 else 0.5, color="white" if ref_bar else col,
                        edgecolor=col, hatch="////" if ref_bar else None, linewidth=0.8)
                ax.text(v + (0.03 if v >= 0 else -0.03) * span, yy, lab, va="center",
                        ha="left" if v >= 0 else "right", fontsize=fs * 0.62, color=INK_2)
        ax.axvline(0, color=INK, linewidth=0.9)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-span * 1.7, span * 1.7)
        ax.set_xlabel(f"基本値からのずれ（{unit}）")
    axes[0].set_yticks(y, [PARAM_LABELS.get(r["param"], r["param"]) for r in rows])
    axes[0].set_title(f"閉じこもりの割合の変化\n（基本 {b_ci:+.2f} ポイント）", fontsize=fs * 0.9, fontweight="normal")
    axes[1].set_title(f"町全体の医療費抑制額\n（基本 {b_sv:,.0f} 万円/年、係数0.065）", fontsize=fs * 0.9,
                      fontweight="normal")
    fig.suptitle(f"図{number}　感度分析（{SCENARIO_LABELS[scenario]} − S0）", x=0.01, ha="left", fontweight="bold",
                 fontsize=fs * 1.08)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=TORNADO_COLORS[0], label="下限側の値"),
                            Patch(color=TORNADO_COLORS[1], label="上限側の値")],
                   loc="lower right", fontsize=fs * 0.75)
    fig.tight_layout()
    if "参考" in d and d["参考"].any():
        ref = "※ 外出の頻度のキャリブレーションが許容差（±3ポイント）に収まらなかった設定（参考値、斜線の棒。並びの順位には使わない）"
        caption = f"{caption}\n{ref}" if caption else ref
    if caption:
        note(axes[0], caption)
    return fig


TORNADO_COLORS = ["#6F8FCF", "#D2602C"]

PARAM_LABELS = {
    "vehicle_capacity": "車両の定員", "spur_max_m": "枝道の最大長", "p_cannot_walk_500m": "500m歩けない割合",
    "car_shares": "車の利用の割合", "q_family": "家族の送迎の確率", "p_center": "中心部へ行く割合",
    "p_cannot_book": "予約できない割合", "bus_trips_per_day": "路線バスの便数", "n_valleys": "幹線の数",
    "r_max_km": "中心部からの最遠距離", "time_window_min": "時間枠", "transfer_buffer_min": "乗り継ぎの余裕",
    "drt_shift_end": "DRTの運行の終わり", "stop_fixed_mode": "停車時間の数え方", "dispatch_method": "配車の方法",
    "tabu_tenure": "タブー期間", "steps_out": "外出日の歩数", "steps_out_persona_c": "住民像Cの外出日の歩数",
    "steps_out_drt_target": "DRTの対象者の外出日の歩数",
    "access_baseline": "徒歩の歩数の扱い", "n_vehicles": "DRTの台数",
}


def fig_s2_s3(items, *, size="paper", caption=""):
    """図11 フィーダー型（S2）と補完型（S3）の比較。items は（見出し, 単位, S2 の値, S3 の値, 書式）の並び。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    n = len(items)
    fig, axes = plt.subplots(1, n, figsize=(w, h * 0.85))
    fs = plt.rcParams["font.size"]
    for ax, (title, unit, v2, v3, fmt, *rest) in zip(axes, items):
        empty_text = rest[0] if rest else "—"
        vals = [v2, v3]
        ax.bar([0, 1], [0 if v is None or np.isnan(v) else v for v in vals], 0.62,
               color=[SCENARIO_COLORS["S2"], SCENARIO_COLORS["S3"]])
        top = np.nanmax([v if v is not None else np.nan for v in vals] + [1e-9])
        for x, v in zip([0, 1], vals):
            txt = (empty_text if v is None or np.isnan(v) else fmt.format(v))
            ax.text(x, (0 if v is None or np.isnan(v) else v) + top * 0.03, txt, ha="center", va="bottom",
                    fontsize=fs * 0.78)
        ax.set_xticks([0, 1], ["S2", "S3"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.grid(False)
        ax.set_ylim(0, top * 1.25)
        ax.set_title(f"{title}\n（{unit}）", fontsize=fs * 0.78, fontweight="normal", loc="center")
    fig.suptitle("図11　フィーダー型（S2）と補完型（S3）の比較", x=0.01, ha="left", fontweight="bold",
                 fontsize=fs * 1.08)
    fig.tight_layout()
    if caption:
        note(axes[0], caption)
    return fig


def s2_s3_items(base, ft) -> list[tuple]:
    """図11の項目（見出し, 単位, S2 の値, S3 の値, 書式[, 空のときの文字]）。"""
    b2, b3 = base[base["シナリオ"] == "S2"], base[base["シナリオ"] == "S3"]
    need2 = need3 = np.nan
    target = float(b3["成立率"].mean())
    if len(ft):
        from .results import vehicles_needed
        need2 = vehicles_needed(ft, target, "S2")
        need3 = vehicles_needed(ft, target, "S3")
    items = [
        ("同じ台数での成立率", f"{int(b3['台数'].iloc[0])}台、%", b2["成立率"].mean() * 100, b3["成立率"].mean() * 100,
         "{:.1f}%"),
        ("S3 と同じ成立率に\n必要な台数", f"成立率 {target * 100:.0f}%", need2, need3, "{:.0f}台",
         "上限まで届かない" if len(ft) else "台数の実験の後"),
        ("DRTの総走行距離", "km/日", b2["総走行距離（km/日）"].mean(), b3["総走行距離（km/日）"].mean(), "{:,.0f}"),
        ("住民像Cの\n閉じこもりの割合", "%", b2["閉じこもりの割合_C"].mean() * 100, b3["閉じこもりの割合_C"].mean() * 100,
         "{:.1f}%"),
        ("住民像Cの1人あたり\n医療費抑制額", "円/年、係数0.065", b2["1人あたり抑制額_C"].mean(),
         b3["1人あたり抑制額_C"].mean(), "{:,.0f}"),
    ]
    return items


def experiment_figures(folder, rs, st, ft, figs, tables) -> list[str]:
    """実験のフォルダに図1〜11と表1を出す。そろっていない図は飛ばす。"""
    import json as _json
    import pandas as _pd
    from .experiment import load_groups
    from .params import load_params
    from .population import settlement_counts
    from .simulate import build_world
    from . import health as H
    from . import outcomes as OC
    made = []
    ps = load_params()
    base = rs[rs["実験"] == "base"]
    seeds = sorted(base["master_seed"].unique()) if len(base) else []
    cap = f"master_seed {seeds[0]}〜{seeds[-1]}" if seeds else ""
    groups = {g.name: g for g in load_groups(folder)}
    ps_b = load_params(overrides=groups["base"].overrides) if "base" in groups else ps
    # 図1・表1（master_seed=1 の町）
    world = build_world(ps_b, 1)
    save(fig_region(world.region, settlement_counts(world.pop, world.region.n_settlements), caption="master_seed=1"),
         figs / "fig1_region")
    made.append("1")
    OC.table1(world).to_csv(tables / "table1_personas.csv", encoding="utf-8-sig")
    # 図2（キャリブレーション：いまの値で S0 を seed 1〜5 回す）
    from .calibrate import Best, calibration_table, fig_calibration, verify
    cs = list(range(1, int(ps.get("n_seeds_calibration")) + 1))
    per_seed = verify(ps, cs)
    best = Best(ps.get("theta_low_share"), ps.get("theta_mean"), ps.get("theta_conc"), float("nan"), {})
    ct = calibration_table(best, per_seed, ps.get("target_outing_freq"), ps.get("tolerance_pt"))
    ct.to_csv(tables / "calibration.csv", index=False, encoding="utf-8-sig")
    save(fig_calibration(ct, caption=f"master_seed {cs[0]}〜{cs[-1]}"), figs / "fig2_calibration")
    made.append("2")
    if len(base):
        n_by = base.groupby("シナリオ")["master_seed"].nunique().to_dict()
        cap_n = "、".join(f"{k} {v}回" for k, v in sorted(n_by.items()))
        save(fig_closed_in(base, caption=f"{cap_n}。点は平均、線は2.5〜97.5%点"), figs / "fig3_closed_in")
        if "閉じこもりの割合の変化_C" in base:
            save(fig_closed_in_diff(base, caption=f"{cap_n}。点は平均、線は2.5〜97.5%点"), figs / "fig3b_closed_in_diff")
            made.append("3b")
        if "週あたり外出日数の変化_C" in base:
            save(fig_outing_gain(base, caption=f"{cap_n}。点は平均、線は2.5〜97.5%点"), figs / "fig3c_outing_gain")
            made.append("3c")
        save(fig_escaped(base, caption=f"{cap_n}の平均。右の線は抜け出した人数の2.5〜97.5%点"), figs / "fig4_escaped")
        save(fig_town_saving(base, H.coefficients(ps), caption=f"{cap_n}。棒は平均、線は2.5〜97.5%点"),
             figs / "fig6_town_saving")
        made += ["3", "4", "6"]
        # 図5：住民ごとの額（基本実験、すべての seed をまとめる）
        from .results import Store, _steps, _w_bar
        from .experiment import job_key
        store = Store(folder)
        g = groups["base"]
        recs = []
        for s in seeds:
            k0, _ = job_key(ps, "S0", int(s), g.overrides, None)
            if not store.done(k0):
                continue
            a0 = store.arrays(k0)
            wb = _w_bar(ps_b, a0)
            s0 = _steps(ps_b, a0, wb)
            for sc in ["S1", "S2", "S3"]:
                k = g.jobs.get(f"{sc}/{s}")
                if k and store.done(k):
                    sav = H.yearly_saving(_steps(ps_b, store.arrays(k), wb), s0, 0.065)
                    recs.append(_pd.DataFrame({"住民像": a0.persona, "シナリオ": sc, "額": sav}))
        if recs:
            save(fig_saving_dist(_pd.concat(recs), caption=f"{cap_n}の住民をまとめた分布"), figs / "fig5_saving_dist")
            made.append("5")
        # 図9：代表者（master_seed=1）
        k0, _ = job_key(ps, "S0", 1, g.overrides, None)
        if store.done(k0) and all(g.jobs.get(f"{sc}/1") and store.done(g.jobs[f"{sc}/1"]) for sc in ["S1", "S2", "S3"]):
            res = {}
            for sc in ["S0", "S1", "S2", "S3"]:
                a = store.arrays(k0 if sc == "S0" else g.jobs[f"{sc}/1"])
                res[sc] = SimpleNS(outings=SimpleNS(want=a.want, center=a.center, success=a.success, mode=a.mode,
                                                    reason=a.reason, walk_m=a.walk_m.astype(float)))
            m = OC.metrics(ps_b, world, res)
            reps = OC.representatives(world, m.n_out["S0"])
            rt = OC.representative_table(world, reps, res, m)
            rec = OC.representative_records(world, reps, res)
            rt.to_csv(tables / "representatives.csv", index=False, encoding="utf-8-sig")
            rec.to_csv(tables / "representative_days.csv", index=False, encoding="utf-8-sig")
            save(fig_representatives(rt, rec, caption="master_seed=1。右の数字は28日間に中心部へ行けた日数"),
                 figs / "fig9_representatives")
            made.append("9")
        # 図10：タブーサーチの収束（S2、master_seed=1、1日目）
        k = g.jobs.get("S2/1")
        if k and store.done(k) and "tabu_day0" in store.meta(k):
            t = store.meta(k)["tabu_day0"]
            tabu = {"start_m": t["start_m"], "end_m": t["end_m"],
                    **{ph: {kk: np.asarray(v, float) for kk, v in t[ph].items()} for ph in ("spi", "sbr")}}
            nv = store.meta(k)["n_vehicles"]
            save(fig_tabu_convergence(tabu, ps.get("drt_speed_kmh"),
                                      caption=f"S2、master_seed=1、1日目、{nv}台（SBR の組は {ps.raw('tabu_sbr_window_min')} 分以内）"),
                 figs / "fig10_tabu")
            made.append("10")
    n_auto = None
    if len(ft):
        from .simulate import auto_vehicles
        n_auto = auto_vehicles(ps, "S2")["n_vehicles"]
        meth = "、".join(sorted(set(ft["配車"])))
        save(fig_fleet(ft, n_auto, caption=f"master_seed 1〜{int(ft['回数'].max())}（配車：{meth}）。帯は2.5〜97.5%点"),
             figs / "fig7_fleet")
        made.append("7")
    if len(st):
        for sc, num in (("S3", "8"), ("S2", "8b")):
            meth = "、".join(sorted(set(st[st["シナリオ"] == sc]["配車"].dropna())))
            nn = int(st[st["シナリオ"] == sc]["回数"].max()) if len(st[st["シナリオ"] == sc]) else 0
            f = fig_tornado(st, sc, number=num, caption=f"master_seed 1〜{nn} の平均（配車：{meth}）")
            if f is not None:
                save(f, figs / f"fig{num}_tornado_{sc}")
                made.append(num)
    if len(base) and set(["S2", "S3"]) <= set(base["シナリオ"]):
        items = s2_s3_items(base, ft)
        save(fig_s2_s3(items, caption=f"基本実験の平均（{cap}）。必要な台数は図7の台数の実験から直線で補った値"),
             figs / "fig11_s2_s3")
        made.append("11")
    return made


class SimpleNS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# ------------------------------------------------------------------ 図12〜15 現実的な規模のシナリオ（PLAN 10・12章）

REAL_COLOR = SCENARIO_COLORS["S3"]
STEP_STYLES = {"3000": ("-", 1.0), "4000": ((0, (5, 2)), 0.7), "7000": ((0, (1.5, 1.5)), 0.5)}
STEP_LABELS = {"3000": "外出日 3,000歩（基本）", "4000": "4,000歩", "7000": "7,000歩（参考）"}


def fig_realistic_fleet(panels, *, size="slide_full", caption=""):
    """図12 現実的な規模（S3）：台数ごとの医療費抑制額。panels は利用の水準ごとの
    (見出し, 台数, {歩数: (平均, 2.5%点, 97.5%点)}, 成立率)。線は DRT の対象者の外出日の歩数の仮定。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, axes = plt.subplots(1, len(panels), figsize=(w, h), sharey=True)
    axes = np.atleast_1d(axes)
    fs = plt.rcParams["font.size"]
    for ax, (title, veh, series, ok) in zip(axes, panels):
        veh = list(veh)
        for sv, (m, lo, hi) in series.items():
            ls, al = STEP_STYLES[sv]
            ax.fill_between(veh, lo, hi, color=REAL_COLOR, alpha=0.10 * al, linewidth=0)
            ax.plot(veh, m, linestyle=ls, marker="o", color=REAL_COLOR, alpha=al, markersize=5, linewidth=2)
            ax.annotate(f"{STEP_LABELS[sv]}  {m[-1]:.0f}万円", (veh[-1], m[-1]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=fs * 0.82, color=INK)
        ax.set_xticks(veh)
        ax.set_xticklabels([f"{v}台\n成立率{o * 100:.0f}%" for v, o in zip(veh, ok)], fontsize=fs * 0.82)
        ax.set_xlim(veh[0] - 0.3, veh[-1] + 2.2)
        ax.set_title(title, fontsize=fs * 1.0)
        ax.set_ylim(0, None)
    axes[0].set_ylabel("医療費抑制額（万円/年、係数0.065）")
    fig.suptitle("図12　現実的な規模の医療費抑制額（S3 補完型、台数と歩数の仮定ごと）", x=0.01, ha="left",
                 fontsize=fs * 1.08, fontweight="bold", color=INK)
    fig.tight_layout()
    if caption:
        note(axes[0], caption)
    return fig


def fig_realistic_scale(points, per_ride, upper, *, size="slide_full", caption=""):
    """図13 年間の利用回数（片道）と医療費抑制額（両対数）。points は (利用回数, 抑制額万円, 歩数)、
    per_ride は {歩数: 1回あたりの円}、upper は 上限（基本実験）の (利用回数, 抑制額)。抑制額は利用回数に比例する。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, ax = plt.subplots(figsize=(w, h))
    fs = plt.rcParams["font.size"]
    xs = np.geomspace(0.2, 40, 50)
    for sv, yen in per_ride.items():
        ls, al = STEP_STYLES[sv]
        ax.plot(xs, xs * yen, color=INK_2, linewidth=1.2, linestyle=ls, alpha=al, zorder=1,
                label=f"{STEP_LABELS[sv]}：利用1回 約{yen:.0f}円")
        pts = [(x, y) for x, y, v in points if v == sv]
        if pts:
            ax.scatter([p[0] / 1e4 for p in pts], [p[1] for p in pts], s=30, color=REAL_COLOR, alpha=al,
                       edgecolor="white", linewidth=1.0, zorder=3)
    ux, uy = upper
    ax.scatter([ux / 1e4], [uy], s=70, marker="D", color="white", edgecolor=REAL_COLOR, linewidth=2, zorder=3)
    ax.annotate("上限（対象者全員が毎回使う、32台、3,000歩）\n" + f"{uy:,.0f}万円", (ux / 1e4, uy), xytext=(0, -16),
                textcoords="offset points", ha="right", va="top", fontsize=fs * 0.82, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=RULE, fontsize=fs * 0.8,
              title="DRT の対象者の外出日の歩数", title_fontsize=fs * 0.8)
    rx = [p[0] / 1e4 for p in points]
    ax.axvspan(min(rx) * 0.9, max(rx) * 1.1, color=REAL_COLOR, alpha=0.06, zorder=0)
    ax.text(np.sqrt(min(rx) * max(rx)), 6000, "現実的な規模\n（実績の利用に合わせた範囲）", ha="center", va="top",
            fontsize=fs * 0.82, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 40)
    ax.set_ylim(10, 10000)
    ax.set_xticks([0.3, 1, 3, 10, 30])
    ax.set_xticklabels(["0.3", "1", "3", "10", "30"])
    ax.set_yticks([10, 30, 100, 300, 1000, 3000, 10000])
    ax.set_yticklabels(["10", "30", "100", "300", "1,000", "3,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("DRT の年間利用回数（片道、万回）")
    ax.set_ylabel("医療費抑制額（万円/年、係数0.065）")
    ax.set_title("図13　利用回数と医療費抑制額（S3 補完型、30町の平均）")
    fig.tight_layout()
    if caption:
        note(ax, caption)
    return fig


def fig_realistic_users(rows, all_mean, *, size="slide_half", caption=""):
    """図14 登録者の週あたり外出日数：S0 と S3（現実的な規模）。rows は (名前, S0, S3, S3_lo, S3_hi)。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, ax = plt.subplots(figsize=(w, h))
    fs = plt.rcParams["font.size"]
    ys = np.arange(len(rows))[::-1]
    for yv, (name, s0, s3, lo, hi) in zip(ys, rows):
        ax.plot([s0, s3], [yv, yv], color=RULE, linewidth=3, zorder=1, solid_capstyle="round")
        ax.plot([lo, hi], [yv, yv], color=REAL_COLOR, linewidth=1.2, zorder=2)
        ax.scatter([s0], [yv], s=70, color=SCENARIO_COLORS["S0"], edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter([s3], [yv], s=70, color=REAL_COLOR, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(f"{s0:.1f}", (s0, yv), xytext=(-6, 9), textcoords="offset points", ha="right", fontsize=fs * 0.85, color=INK)
        ax.annotate(f"{s3:.1f}（+{s3 - s0:.1f}）", (s3, yv), xytext=(6, 9), textcoords="offset points", ha="left",
                    fontsize=fs * 0.85, color=INK)
    ax.axvline(all_mean, color=INK_2, linewidth=0.9, linestyle=(0, (3, 2)))
    ax.text(all_mean, ys[-1] - 0.55, f" 高齢者全体の平均 {all_mean:.1f}日（S0）", fontsize=fs * 0.8, color=INK_2, va="center")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 7)
    ax.set_ylim(ys[-1] - 0.9, ys[0] + 0.6)
    ax.set_xlabel("週あたり外出日数")
    ax.grid(axis="y", visible=False)
    ax.scatter([], [], s=50, color=SCENARIO_COLORS["S0"], label="S0 現状")
    ax.scatter([], [], s=50, color=REAL_COLOR, label="S3 補完型（現実的な規模）")
    ax.legend(loc="lower left", frameon=False, ncol=1)
    ax.set_title("図14　DRT に登録した人の外出")
    fig.tight_layout()
    if caption:
        note(ax, caption)
    return fig


def fig_realistic_benchmark(per_capita, per_member, *, size="slide_full", caption=""):
    """図15 実績とモデルの合わせ方。per_capita・per_member は (名前, 値, 注, モデルか) の並び。
    左：人口1人あたりの年間利用回数、右：会員1人あたりの年間利用回数。"""
    (w, h), scale = SIZES[size]
    apply_style(scale)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(w, h), gridspec_kw={"width_ratios": [1.3, 1]})
    fs = plt.rcParams["font.size"]
    for ax, items, unit, xmax in ((a1, per_capita, "回", None), (a2, per_member, "回", None)):
        ys = np.arange(len(items))[::-1]
        vals = [it[1] for it in items]
        cols = [REAL_COLOR if it[3] else SCENARIO_COLORS["S0"] for it in items]
        ax.barh(ys, vals, height=0.56, color=cols, edgecolor="white", linewidth=2)
        top = max(vals) * 1.9
        for yv, it in zip(ys, items):
            fmt = f"{it[1]:.2f}{unit}" if it[1] < 10 else f"{it[1]:.0f}{unit}"
            ax.text(it[1] + top * 0.01, yv, fmt + (f"\n{it[2]}" if it[2] else ""), va="center",
                    fontsize=fs * 0.78, color=INK, linespacing=1.2)
        ax.set_yticks(ys)
        ax.set_yticklabels([it[0] for it in items])
        ax.set_xlim(0, top)
        ax.grid(axis="y", visible=False)
    a1.set_xlabel("人口1人あたりの年間利用回数（片道）")
    a2.set_xlabel("会員1人あたりの年間利用回数（片道）")
    a1.set_title("図15　実績の利用とモデルの合わせ方")
    fig.tight_layout()
    if caption:
        note(a1, caption)
    return fig
