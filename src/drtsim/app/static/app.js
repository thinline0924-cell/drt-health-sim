"use strict";
// DRT健康シミュレーターの画面。サーバー（python -m drtsim.app）から JSON と図を受け取って描く。

const $ = (s) => document.querySelector(s);
const SC_NAME = { S0: "S0 現状", S1: "S1 全面", S2: "S2 フィーダー", S3: "S3 補完" };
const SC_LONG = { S1: "S1 DRT全面", S2: "S2 フィーダー", S3: "S3 補完型" };
const TAB_NAME = { town: "町と住民", run: "シナリオ実行", results: "結果", sens: "感度分析", export: "図の書き出し", params: "設定値" };
const READY = new Set(["results", "export"]);

const state = { folder: "", results: null, figs: [], fig: "fig6_town_saving" };

// ------------------------------------------------------------------ 数の書き方
const nf = (d) => new Intl.NumberFormat("ja-JP", { minimumFractionDigits: d, maximumFractionDigits: d });
const F = {
  int: (v) => nf(0).format(v),
  pct1: (v) => nf(1).format(v * 100) + "%",
  pct2: (v) => nf(2).format(v * 100) + "%",
  ppl: (v) => nf(1).format(v) + "人",
  day: (v) => nf(1).format(v) + "日",
  min: (v) => nf(1).format(v) + "分",
  km: (v) => nf(0).format(v) + "km",
  steps: (v) => nf(0).format(v) + "歩",
  car: (v) => nf(0).format(v) + "台",
  man: (v) => (Math.abs(v) >= 1e4 ? nf(0).format(v / 1e4) + "万円" : nf(0).format(v) + "円"),
  yen: (v) => nf(0).format(v) + "円",
};
// 大きな数字のカード用：数字と単位を分ける
function split(v, kind) {
  if (kind === "man") return Math.abs(v) >= 1e4 ? [nf(0).format(v / 1e4), "万円"] : [nf(0).format(v), "円"];
  if (kind === "yen") return [nf(0).format(v), "円"];
  if (kind === "ppl") return [nf(1).format(v), "人"];
  if (kind === "pct1") return [nf(1).format(v * 100), "%"];
  return [String(v), ""];
}
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path) {
  const r = await fetch(path);
  const j = await r.json().catch(() => ({ error: "サーバーから返事がありません" }));
  if (!r.ok) throw new Error(j.error || "うまく動きませんでした");
  return j;
}
const q = (o) => new URLSearchParams(o).toString();

// ------------------------------------------------------------------ タブとメニュー
function showTab(name) {
  if (!TAB_NAME[name]) name = "results";
  document.querySelectorAll(".tab").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  $("#view-results").hidden = name !== "results";
  $("#view-export").hidden = name !== "export";
  $("#view-later").hidden = READY.has(name);
  $("#later-title").textContent = TAB_NAME[name];
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name === "export") loadFigures();
}
function menu(open) {
  $("#drawer").hidden = !open;
  $("#scrim").hidden = !open;
  $("#menu-open").setAttribute("aria-expanded", String(open));
  if (open) $("#menu-close").focus();
}
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
document.addEventListener("click", (e) => {
  const go = e.target.closest("[data-go]");
  if (go) { menu(false); showTab(go.dataset.go); }
});
$("#menu-open").addEventListener("click", () => menu(true));
$("#menu-close").addEventListener("click", () => menu(false));
$("#scrim").addEventListener("click", () => menu(false));
$("#drawer").addEventListener("keydown", (e) => { if (e.key === "Escape") menu(false); });
$("#open-folder").addEventListener("click", async () => {
  menu(false);
  await fetch("/api/open-folder?" + q({ folder: state.folder }), { method: "POST" });
});

// ------------------------------------------------------------------ 実験のフォルダ
async function loadFolders() {
  const fs = await api("/api/folders");
  const sel = $("#folder");
  sel.innerHTML = fs.map((f) => {
    const prog = f.total && f.done < f.total ? `　計算中 ${F.int(f.done)}/${F.int(f.total)}` : "";
    return `<option value="${esc(f.name)}">${esc(f.label)}${prog}</option>`;
  }).join("") || `<option value="">実験がまだありません</option>`;
  const first = fs.find((f) => f.has_summary) || fs[0];
  if (first) sel.value = first.name;
  state.folder = sel.value;
}
$("#folder").addEventListener("change", () => {
  state.folder = $("#folder").value;
  state.figs = [];
  loadResults();
  if (!$("#view-export").hidden) loadFigures();
});

// ------------------------------------------------------------------ 結果
const ALL_ROWS = (c) => [
  ["DRTの台数", "台数", "car", true],
  ["閉じこもりの割合", "閉じこもりの割合", "pct2"],
  ["閉じこもりから抜け出した人", "閉じこもりから抜け出した人数", "ppl", true],
  ["閉じこもりになった人", "閉じこもりになった人数", "ppl", true],
  ["中心部への外出（週あたり）", "中心部への週あたり外出日数", "day"],
  ["1日の平均歩数", "1日の平均歩数", "steps"],
  ["町全体の医療費抑制（年）", `医療費抑制額_${c}_計`, "man", true],
  ["予約の成立率", "成立率", "pct1", true],
  ["平均の待ち時間", "平均待ち時間（分）", "min", true],
  ["DRTの総走行距離（日）", "総走行距離（km/日）", "km", true],
];
const PERSONA_ROWS = (p) => [
  ["人数", `人数_${p}`, "int"],
  ["閉じこもりの割合", `閉じこもりの割合_${p}`, "pct2"],
  ["閉じこもりから抜け出した人", `抜け出した人数_${p}`, "ppl", true],
  ["閉じこもりになった人", `なった人数_${p}`, "ppl", true],
  ["中心部への外出（週あたり）", `中心部への週あたり外出日数_${p}`, "day"],
  ["1人あたり医療費抑制（年、係数0.065）", `1人あたり抑制額_${p}`, "yen", true],
];

async function loadResults() {
  $("#results-body").innerHTML = `<p class="note">読み込んでいます…</p>`;
  try {
    state.results = await api("/api/results?" + q({ folder: state.folder }));
  } catch (e) {
    state.results = null;
    $("#results-body").innerHTML = `<div class="empty"><span class="h2">結果を読めませんでした</span><span class="note">${esc(e.message)}</span></div>`;
    return;
  }
  renderResults();
}
["#f-sc", "#f-persona", "#f-coef", "#f-ci"].forEach((s) => $(s).addEventListener("change", renderResults));

function cell(m, sc) { return (m && m[sc]) || null; }

function renderResults() {
  const R = state.results;
  if (!R || !R.ready) {
    $("#results-body").innerHTML = `<div class="empty"><span class="h2">まだ結果の表がありません</span>
      <span class="note">基本の実験の計算が終わり、表と図を作ると、ここに出ます。</span></div>`;
    return;
  }
  const M = R.metrics, sc = $("#f-sc").value, p = $("#f-persona").value, c = $("#f-coef").value, ci = $("#f-ci").value === "1";
  const savKey = p ? `1人あたり抑制額_${p}` : `医療費抑制額_${c}_計`;
  const savKind = p ? "yen" : "man";
  const escKey = p ? `抜け出した人数_${p}` : "閉じこもりから抜け出した人数";
  const becKey = p ? `なった人数_${p}` : "閉じこもりになった人数";
  const v = (k, s = sc) => cell(M[k], s);

  // カード
  const sav = v(savKey), esc1 = v(escKey), bec = v(becKey), ok = v("成立率"), nv = v("台数"), wait = v("平均待ち時間（分）");
  const card = (label, val, kind, sub, blue = false) => {
    if (!val || val.mean == null) return `<div class="kpi${blue ? " blue" : ""}"><span class="k-label">${label}</span><span class="k-val">—</span><span class="k-sub">${sub || ""}</span></div>`;
    const [n, u] = split(val.mean, kind);
    return `<div class="kpi${blue ? " blue" : ""}"><span class="k-label">${label}</span>
      <span class="k-val">${n}<span class="k-unit">${u}</span></span><span class="k-sub">${sub || ""}</span></div>`;
  };
  const range = (x, kind) => (ci && x && x.lo != null ? `95%の幅 ${F[kind](x.lo)}〜${F[kind](x.hi)}` : "");
  const pName = p ? `住民像${p}の` : "";
  const notes = p && c !== "0.065" ? "　1人あたりは係数0.065だけ計算しています" : "";
  let html = `<section class="kpis">
    ${card(p ? `${pName}1人あたり医療費抑制（年）${sc}` : `町全体の医療費抑制（年）${SC_LONG[sc]}`, sav, savKind, range(sav, savKind) + notes)}
    ${card(`${pName}閉じこもりから抜け出した人 ${sc}`, esc1, "ppl", bec ? `閉じこもりになった人 ${F.ppl(bec.mean)}` : "")}
    ${card(`予約の成立率 ${sc}`, ok, "pct1", nv && nv.mean ? `${F.car(nv.mean)}　平均の待ち ${F.min(wait.mean)}` : "", true)}
  </section>`;

  // 棒グラフ
  const scs = ["S1", "S2", "S3"].filter((s) => v(savKey, s));
  const vals = scs.map((s) => v(savKey, s));
  const hiAll = Math.max(0, ...vals.map((x) => (ci && x.hi != null ? x.hi : x.mean)));
  const loAll = Math.min(0, ...vals.map((x) => (ci && x.lo != null ? x.lo : x.mean)));
  const top = nice(hiAll), bot = loAll < 0 ? -nice(-loAll) : 0, span = top - bot || 1;
  const X = (x) => ((x - bot) / span) * 100;
  const bars = scs.map((s, i) => {
    const x = vals[i], l = X(Math.min(0, x.mean)), w = Math.abs(X(x.mean) - X(0));
    const wh = ci && x.lo != null ? `<div class="whisk" style="left:${X(x.lo)}%;width:${X(x.hi) - X(x.lo)}%"></div>` : "";
    const zero = bot < 0 ? `<div class="zero" style="left:${X(0)}%"></div>` : "";
    return `<div class="bar"><span class="bar-name">${SC_LONG[s]}</span>
      <div class="track"><div class="fill" style="left:${l}%;width:${w}%;background:var(--${s})"></div>${wh}${zero}</div>
      <span class="bar-val">${F[savKind](x.mean)}</span></div>`;
  }).join("");
  const unit = savKind === "man" ? (top >= 1e4 ? "万円" : "円") : "円";
  const ax = (x) => (savKind === "man" && Math.abs(top) >= 1e4 ? nf(0).format(x / 1e4) : nf(0).format(x));
  const ticks = [[top, `${ax(top)}${unit}`], [0, "0"]];
  if (bot < 0 && X(0) > 12) ticks.push([bot, ax(bot)]);
  if (bot === 0) ticks.push([top / 2, ax(top / 2)]);
  const axis = ticks.map(([x, t]) => `<span style="left:${X(x)}%">${t}</span>`).join("");
  const nseed = (s) => (v(savKey, s) || {}).n;
  const ns = scs.map((s) => `${s} ${nseed(s)}通り`).join("、");
  html += `<div class="cols">
    <section class="col">
      <div class="h2row"><h2 class="h2">${p ? `住民像${p}の1人あたり医療費抑制（年）` : "年間の医療費抑制額"}</h2>
        ${p ? "" : `<button class="link" data-fig="fig6_town_saving">図6として書き出す</button>`}</div>
      <div class="bars">${bars}</div>
      <div class="axis"><div class="axis-in">${axis}</div></div>
      <p class="note">${ci ? `黒い線は町の作り方を変えた結果の95%の幅（${ns}）。` : `町の作り方を変えた結果の平均（${ns}）。`}係数は ${p ? "0.065" : c} 円／歩。</p>
    </section>`;

  // 表
  const rows = p ? PERSONA_ROWS(p) : ALL_ROWS(c);
  const head = `<tr><th scope="col" style="text-align:left;width:32%">指標</th>${R.scenarios.map((s) =>
    `<th scope="col" class="${s === sc ? "hl" : ""}">${SC_NAME[s]}</th>`).join("")}</tr>`;
  const body = rows.map(([label, key, kind, drtOnly]) => {
    const tds = R.scenarios.map((s) => {
      const x = v(key, s);
      if (!x || x.mean == null || (drtOnly && s === "S0")) return `<td class="${s === sc ? "hl" : ""}">—</td>`;
      const r = ci && x.lo != null && x.hi !== x.lo ? `<span class="ci">${F[kind](x.lo)}〜${F[kind](x.hi)}</span>` : "";
      return `<td class="${s === sc ? "hl" : ""}">${F[kind](x.mean)}${r}</td>`;
    }).join("");
    return `<tr><th scope="row">${label}</th>${tds}</tr>`;
  }).join("");
  html += `<section class="col wide">
      <h2 class="h2">シナリオ別のまとめ${p ? `（住民像${p}）` : ""}</h2>
      <div class="t-wrap"><table class="t" id="summary"><thead>${head}</thead><tbody>${body}</tbody></table></div>
      <div class="row-btns">
        <button class="btn primary" id="t-csv">表をExcel用に保存</button>
        <button class="btn" id="t-copy">コピー</button>
        <span class="note" id="t-msg" role="status"></span>
      </div>
    </section></div>`;
  $("#results-body").innerHTML = html;
  $("#t-csv").addEventListener("click", () => saveTable(rows, sc, p));
  $("#t-copy").addEventListener("click", () => copyTable(rows));
  document.querySelectorAll("[data-fig]").forEach((b) => b.addEventListener("click", () => { state.fig = b.dataset.fig; showTab("export"); }));
}

function nice(x) {
  if (x <= 0) return 1;
  const e = Math.pow(10, Math.floor(Math.log10(x))), m = x / e;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * e;
}

function tableRows(rows) {
  const R = state.results, M = R.metrics;
  const out = [["指標", ...R.scenarios.flatMap((s) => [`${s} 平均`, `${s} 2.5%`, `${s} 97.5%`])]];
  rows.forEach(([label, key, kind, drtOnly]) => {
    out.push([label, ...R.scenarios.flatMap((s) => {
      const x = (M[key] || {})[s];
      if (!x || x.mean == null || (drtOnly && s === "S0")) return ["", "", ""];
      return [x.mean, x.lo ?? "", x.hi ?? ""];
    })]);
  });
  return out;
}
function saveTable(rows, sc, p) {
  const csv = tableRows(rows).map((r) => r.map((c) => (/[",\n]/.test(String(c)) ? `"${String(c).replace(/"/g, '""')}"` : c)).join(",")).join("\r\n");
  const blob = new Blob(["﻿" + csv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `結果のまとめ${p ? "_住民像" + p : ""}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
  $("#t-msg").textContent = "保存しました";
}
async function copyTable(rows) {
  const t = $("#summary");
  const tsv = [...t.rows].map((r) => [...r.cells].map((c) => c.childNodes[0] ? c.childNodes[0].textContent : "").join("\t")).join("\n");
  try {
    await navigator.clipboard.writeText(tsv);
    $("#t-msg").textContent = "コピーしました。Excel やスライドの表に貼れます";
  } catch {
    $("#t-msg").textContent = "コピーできませんでした";
  }
}

// ------------------------------------------------------------------ 図の書き出し
async function loadFigures() {
  if (!state.figs.length) {
    try {
      state.figs = await api("/api/figures?" + q({ folder: state.folder }));
    } catch (e) {
      $("#figlist").innerHTML = `<p class="note">${esc(e.message)}</p>`;
      return;
    }
  }
  if (!state.figs.find((f) => f.key === state.fig) && state.figs.length) state.fig = state.figs[0].key;
  $("#figlist").innerHTML = state.figs.map((f) =>
    `<button class="fig" data-key="${f.key}" aria-current="${f.key === state.fig}"><span class="num">${f.num}</span>${esc(f.name)}</button>`).join("")
    || `<p class="note">まだ図がありません</p>`;
  document.querySelectorAll(".fig").forEach((b) => b.addEventListener("click", () => { state.fig = b.dataset.key; loadFigures(); }));
  renderFigure();
}
["#o-size", "#o-fmt"].forEach((s) => $(s).addEventListener("change", renderFigure));

function figUrl(fmt, download) {
  const f = state.figs.find((x) => x.key === state.fig);
  const size = f && f.redraw ? $("#o-size").value : "paper";
  const o = { folder: state.folder, key: state.fig, size, fmt };
  if (download) o.download = 1;
  return "/api/figure?" + q(o);
}
function renderFigure() {
  const f = state.figs.find((x) => x.key === state.fig);
  if (!f) return;
  const size = $("#o-size");
  size.disabled = !f.redraw;
  if (!f.redraw) size.value = "paper";
  $("#fig-title").textContent = `${f.num}　${f.name}`;
  $("#fig-note").textContent = f.redraw ? "" : "この図は論文の大きさだけです（描くのに時間がかかるため）。";
  $("#frame").classList.toggle("r169", size.value === "slide_full");
  const img = $("#fig-img");
  $("#fig-busy").hidden = false;
  $("#o-msg").textContent = "";
  img.onload = () => { $("#fig-busy").hidden = true; };
  img.onerror = () => { $("#fig-busy").hidden = true; $("#o-msg").textContent = "この図を描けませんでした"; };
  img.alt = `${f.num} ${f.name}`;
  img.src = figUrl("png");
  $("#o-save").href = figUrl($("#o-fmt").value, true);
}
$("#o-copy").addEventListener("click", async () => {
  const msg = $("#o-msg");
  try {
    const blob = await (await fetch(figUrl("png"))).blob();
    await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
    msg.textContent = "コピーしました。スライドで貼り付け（Ctrl+V）できます";
  } catch {
    msg.textContent = "コピーできませんでした。「保存する」を使ってください";
  }
});

// ------------------------------------------------------------------ はじめ
(async function start() {
  try {
    await loadFolders();
  } catch (e) {
    $("#engine").textContent = "計算エンジンにつながりません";
  }
  showTab(location.hash.slice(1) || "results");
  loadResults();
})();
