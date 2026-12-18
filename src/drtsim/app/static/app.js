"use strict";
// DRT健康シミュレーターの画面。サーバー（python -m drtsim.app）から JSON と図を受け取って描く。

const $ = (s) => document.querySelector(s);
const SC_NAME = { S0: "S0 現状", S1: "S1 全面", S2: "S2 フィーダー", S3: "S3 補完" };
const SC_LONG = { S1: "S1 DRT全面", S2: "S2 フィーダー", S3: "S3 補完型" };
const TAB_NAME = { town: "町と住民", run: "シナリオ実行", results: "結果", sens: "感度分析", export: "図の書き出し", params: "設定値" };
const VIEWS = ["town", "run", "results", "sens", "export", "params"];

const state = { folder: "", results: null, real: null, figs: [], fig: "fig12_realistic_fleet" };

// ------------------------------------------------------------------ 数の書き方
const nf = (d) => new Intl.NumberFormat("ja-JP", { minimumFractionDigits: d, maximumFractionDigits: d });
const F = {
  int: (v) => nf(0).format(v),
  pct1: (v) => nf(1).format(v * 100) + "%",
  pct2: (v) => nf(2).format(v * 100) + "%",
  ppl: (v) => nf(1).format(v) + "人",
  day: (v) => nf(1).format(v) + "日",
  dday: (v) => (v > 0 ? "+" : "") + nf(2).format(v) + "日",
  dyr: (v) => (v > 0 ? "+" : "") + nf(0).format(v) + "日",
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
  if (kind === "dyr") return [(v > 0 ? "+" : "") + nf(0).format(v), "日/年"];
  if (kind === "dday") return [(v > 0 ? "+" : "") + nf(2).format(v), "日/週"];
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
  VIEWS.forEach((v) => { $("#view-" + v).hidden = v !== name; });
  state.tab = name;
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  if (name === "export") loadFigures();
  if (name === "town") loadTown();
  if (name === "run") pollRun();
  if (name === "sens") loadSens();
  if (name === "params") loadParams();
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
  const fg = e.target.closest("[data-fig]");
  if (fg) { state.fig = fg.dataset.fig; showTab("export"); }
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
  state.town = state.sens = null;
  loadResults();
  showTab(state.tab);
});

// ------------------------------------------------------------------ 結果
const ALL_ROWS = (c) => [
  ["DRTの台数", "台数", "car", true],
  ["外出の日数（1人・週あたり）", "週あたり外出日数", "day"],
  ["S0より増えた外出（1人・週あたり）", "週あたり外出日数の変化", "dday", true],
  ["町全体で増えた外出（年）", "外出日数の増加（町全体、日/年）", "dyr", true],
  ["外出が増えた人", "外出が増えた人数", "ppl", true],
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
  ["外出の日数（1人・週あたり）", `週あたり外出日数_${p}`, "day"],
  ["S0より増えた外出（1人・週あたり）", `週あたり外出日数の変化_${p}`, "dday", true],
  ["町全体で増えた外出（年）", `外出日数の増加_${p}（町全体、日/年）`, "dyr", true],
  ["閉じこもりの割合", `閉じこもりの割合_${p}`, "pct2"],
  ["閉じこもりから抜け出した人", `抜け出した人数_${p}`, "ppl", true],
  ["閉じこもりになった人", `なった人数_${p}`, "ppl", true],
  ["中心部への外出（週あたり）", `中心部への週あたり外出日数_${p}`, "day"],
  ["1人あたり医療費抑制（年、係数0.065）", `1人あたり抑制額_${p}`, "yen", true],
];

async function loadResults() {
  $("#results-body").innerHTML = `<p class="note">読み込んでいます…</p>`;
  try {
    [state.results, state.real] = await Promise.all([api("/api/results?" + q({ folder: state.folder })),
      api("/api/realistic").catch(() => ({ ready: false }))]);
  } catch (e) {
    state.results = null;
    $("#results-body").innerHTML = `<div class="empty"><span class="h2">結果を読めませんでした</span><span class="note">${esc(e.message)}</span></div>`;
    return;
  }
  renderResults();
}
["#f-scale", "#f-sc", "#f-level", "#f-nv", "#f-steps", "#f-persona", "#f-coef", "#f-ci"].forEach((s) => $(s).addEventListener("change", renderResults));

function cell(m, sc) { return (m && m[sc]) || null; }

function renderResults() {
  const real = $("#f-scale").value === "real";
  document.querySelectorAll(".real-only").forEach((e) => { e.hidden = !real; });
  document.querySelectorAll(".upper-only").forEach((e) => { e.hidden = real; });
  $("#f-sc").querySelector('option[value="S1"]').disabled = real;     // S1 は現実的な規模を回していない
  if (real && $("#f-sc").value === "S1") $("#f-sc").value = "S3";
  if (real) return renderReal();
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
  const gainKey = p ? `週あたり外出日数の変化_${p}` : "外出日数の増加（町全体、日/年）";
  const gainKind = p ? "dday" : "dyr";
  const becKey = p ? `なった人数_${p}` : "閉じこもりになった人数";
  const v = (k, s = sc) => cell(M[k], s);

  // カード
  const sav = v(savKey), esc1 = v(escKey), bec = v(becKey), gain = v(gainKey), ok = v("成立率"), nv = v("台数"), wait = v("平均待ち時間（分）");
  const card = (label, val, kind, sub, blue = false) => {
    if (!val || val.mean == null) return `<div class="kpi${blue ? " blue" : ""}"><span class="k-label">${label}</span><span class="k-val">—</span><span class="k-sub">${sub || ""}</span></div>`;
    const [n, u] = split(val.mean, kind);
    return `<div class="kpi${blue ? " blue" : ""}"><span class="k-label">${label}</span>
      <span class="k-val">${n}<span class="k-unit">${u}</span></span><span class="k-sub">${sub || ""}</span></div>`;
  };
  const range = (x, kind) => (ci && x && x.lo != null ? `町による違い ${F[kind](x.lo)}〜${F[kind](x.hi)}` : "");
  const pName = p ? `住民像${p}の` : "";
  const notes = p && c !== "0.065" ? "　1人あたりは係数0.065だけ計算しています" : "";
  let html = `<section class="kpis">
    ${card(p ? `${pName}1人あたり医療費抑制（年）${sc}` : `町全体の医療費抑制（年）${SC_LONG[sc]}`, sav, savKind, range(sav, savKind) + notes)}
    ${card(p ? `${pName}1人あたり増えた外出 ${sc}` : `町全体で増えた外出（年）${sc}`, gain, gainKind,
      (range(gain, gainKind) ? range(gain, gainKind) + "　" : "") + (esc1 ? `閉じこもりから抜け出した人 ${F.ppl(esc1.mean)}` : ""))}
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
      <p class="note">${ci ? `黒い線は町による違い（町の作り方を変えた結果の2.5〜97.5%点、${ns}）。パラメータの不確かさは含まない。` : `町の作り方を変えた結果の平均（${ns}）。`}係数は ${p ? "0.065" : c} 円／歩。</p>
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
}

// 現実的な規模（実績に合わせた登録の割合・利用の確率 × 2〜5台 × 歩数の仮定、PLAN 10・12章）
const RF = {
  man: (v) => F.man(v * 1e4),          // 万円で来る
  yen: F.yen, pct1: F.pct1, ppl: F.ppl, dyr: F.dyr, day: F.day, km: F.km,
  times2: (v) => nf(2).format(v) + "回", times1: (v) => nf(1).format(v) + "回", times0: (v) => nf(0).format(v) + "回",
};
function realRows(c) {
  const k = (c === "0.065" || c === "0.072" ? "基本" : "下限") + c;
  return [
    ["医療費抑制額（年）", `医療費抑制額（万円/年、${k}）`, "man"],
    ["利用1回あたりの抑制額", `利用1回あたり抑制額（円、${k}）`, "yen"],
    ["予約の成立率", "成立率", "pct1"],
    ["登録して予約できる人", "登録して予約できる対象者（人）", "ppl"],
    ["4週間に一度でも使った人", "期間中に使った人（人）", "ppl"],
    ["登録した人の外出（週あたり）", "_registered", "day"],
    ["町全体で増えた外出（年）", "外出日数の増加（町全体、日/年）", "dyr"],
    ["人口1人あたりの年間利用", "人口あたり年間利用回数", "times2"],
    ["会員1人あたりの年間利用", "会員1人あたり年間利用回数", "times0"],
    ["1台あたりの利用（片道、1日）", "1台あたり利用（片道/日）", "times1"],
    ["総走行距離（1日）", "総走行距離（km/日）", "km"],
    ["閉じこもりから抜け出した人", "閉じこもりから抜け出した人数", "ppl"],
  ];
}
function realVal(row, key) {
  if (key === "_registered") {
    const b = row["週あたり外出日数（登録者、S0）"].mean, x = row["週あたり外出日数の変化（登録者）"];
    return { mean: b + x.mean, lo: x.lo == null ? null : b + x.lo, hi: x.hi == null ? null : b + x.hi };
  }
  return row[key];
}
const hasBand = (x) => x && x.lo != null && x.hi != null && Math.abs(x.hi - x.lo) > 1e-6 * Math.max(1, Math.abs(x.mean));
function renderReal() {
  const RR = state.real;
  if (!RR || !RR.ready) {
    $("#results-body").innerHTML = `<div class="empty"><span class="h2">現実的な規模の計算がまだです</span>
      <span class="note">「シナリオ実行」タブの「回す部分」で「現実的な規模」を選んで回すと、ここに出ます。</span></div>`;
    return;
  }
  const sc = $("#f-sc").value === "S2" ? "S2" : "S3", lv = $("#f-level").value, nv = Number($("#f-nv").value);
  const sv = $("#f-steps").value, c = $("#f-coef").value, ci = $("#f-ci").value === "1";
  const D = RR.data[`${sc}_${lv}_${sv}`], idx = RR.vehicles.indexOf(nv), row = D.rows[idx], rows = realRows(c);
  const savKey = rows[0][1], perKey = rows[1][1];
  const sav = row[savKey], ok = row["成立率"], reg = realVal(row, "_registered"), dreg = row["週あたり外出日数の変化（登録者）"];
  const rng = (x, f) => (ci && hasBand(x) ? `町による違い ${RF[f](x.lo)}〜${RF[f](x.hi)}` : "");
  const card = (label, n, u, sub, blue = false) => `<div class="kpi${blue ? " blue" : ""}"><span class="k-label">${label}</span>
      <span class="k-val">${n}<span class="k-unit">${u}</span></span><span class="k-sub">${sub}</span></div>`;
  const [sn, su] = split(sav.mean * 1e4, "man");
  const stepName = { 7000: "外出日7,000歩（参考）", 4000: "外出日4,000歩", 3000: "外出日3,000歩（基本）" }[sv];
  let html = `<section class="kpis">
    ${card(`町全体の医療費抑制（年）${SC_LONG[sc]}・${nv}台・${stepName}`, sn, su, `${rng(sav, "man")}　利用1回あたり ${F.yen(row[perKey].mean)}`)}
    ${card(`登録した人の外出（週あたり）`, nf(1).format(reg.mean), "日/週",
      `現状 ${F.day(row["週あたり外出日数（登録者、S0）"].mean)} から ${F.dday(dreg.mean)}　登録者 約${F.int(row["登録して予約できる対象者（人）"].mean)}人`)}
    ${card(`予約の成立率 ${sc}`, nf(1).format(ok.mean * 100), "%", `${F.car(nv)}　会員1人あたり年 ${RF.times0(row["会員1人あたり年間利用回数"].mean)}`, true)}
  </section>`;

  // 台数ごとの抑制額
  const vals = D.rows.map((r) => r[savKey]);
  const top = nice(Math.max(...vals.map((x) => (ci && x.hi != null ? x.hi : x.mean)))), X = (x) => (x / top) * 100;
  const bars = D.rows.map((r, i) => {
    const x = vals[i], v = RR.vehicles[i], sel = v === nv;
    const wh = ci && hasBand(x) ? `<div class="whisk" style="left:${X(x.lo)}%;width:${X(x.hi) - X(x.lo)}%"></div>` : "";
    return `<div class="bar"><span class="bar-name">${sel ? "<b>" : ""}${v}台${sel ? "</b>" : ""}</span>
      <div class="track"><div class="fill" style="left:0;width:${X(x.mean)}%;background:var(--${sc});opacity:${sel ? 1 : 0.55}"></div>${wh}</div>
      <span class="bar-val">${RF.man(x.mean)}</span></div>`;
  }).join("");
  const axis = [[top, `${nf(top < 10 ? 1 : 0).format(top)}万円`], [top / 2, nf(top < 10 ? 1 : 0).format(top / 2)], [0, "0"]]
    .map(([x, t]) => `<span style="left:${X(x)}%">${t}</span>`).join("");
  const up = RR.upper[sc];
  const sens = (RR.sensitivity || []).map((r) => `<tr><th scope="row">${esc(r["項目"])}</th><td style="text-align:left">${esc(r["値"])}</td>
      <td>${RF.man(r["医療費抑制額（万円/年）"])}</td><td>${nf(2).format(r["基本との比"])}</td><td>${r["成立率"] == null ? "—" : F.pct1(r["成立率"])}</td></tr>`).join("");
  html += `<div class="cols">
    <section class="col">
      <div class="h2row"><h2 class="h2">台数ごとの医療費抑制額（年）</h2><button class="link" data-fig="fig12_realistic_fleet">図12として書き出す</button></div>
      <div class="bars">${bars}</div>
      <div class="axis"><div class="axis-in">${axis}</div></div>
      <p class="note">${esc(RR.levels[lv])}、${stepName}。${ci ? "黒い線は町による違い（30町の2.5〜97.5%点、パラメータの不確かさは含まない）。" : "30町の平均。"}係数は ${c} 円／歩。</p>
      <p class="note">登録した人は、中心部へ行きたい日の約${nf(1).format(RR.use * 100)}%で DRT を使う（会員1人あたり年 約${nf(0).format(RR.per_member)}回の島原市の実績に合わせた）。実績の利用のうち高齢者の分を${nf(0).format(RR.beta * 10)}割とした。</p>
      <p class="note">参考：上限（対象者全員が毎回使う、${F.car(up["台数"])}、外出日3,000歩）は ${RF.man(up["医療費抑制額（万円/年）"])}／年、成立率 ${F.pct1(up["成立率"])}（係数0.065）。</p>
    </section>`;

  // 表：指標 × 台数
  const head = `<tr><th scope="col" style="text-align:left;width:32%">指標</th>${RR.vehicles.map((v) =>
    `<th scope="col" class="${v === nv ? "hl" : ""}">${v}台</th>`).join("")}</tr>`;
  const body = rows.map(([label, key, kind]) => `<tr><th scope="row">${label}</th>${D.rows.map((r, i) => {
    const x = realVal(r, key), hl = RR.vehicles[i] === nv ? "hl" : "";
    const band = ci && hasBand(x) ? `<span class="ci">${RF[kind](x.lo)}〜${RF[kind](x.hi)}</span>` : "";
    return `<td class="${hl}">${RF[kind](x.mean)}${band}</td>`;
  }).join("")}</tr>`).join("");
  html += `<section class="col wide">
      <h2 class="h2">台数別のまとめ（${SC_LONG[sc]}、${esc(RR.levels[lv])}、${stepName}）</h2>
      <div class="t-wrap"><table class="t" id="summary"><thead>${head}</thead><tbody>${body}</tbody></table></div>
      <div class="row-btns">
        <button class="btn primary" id="t-csv">表をExcel用に保存</button>
        <button class="btn" id="t-copy">コピー</button>
        <span class="note" id="t-msg" role="status"></span>
      </div>
    </section></div>
    <section class="col">
      <h2 class="h2">感度分析（紫波町並み・S3・基本の台数）</h2>
      <div class="t-wrap"><table class="t"><thead><tr><th scope="col" style="text-align:left">変えたもの</th><th scope="col" style="text-align:left">値</th><th scope="col">医療費抑制額（年）</th><th scope="col">基本との比</th><th scope="col">成立率</th></tr></thead><tbody>${sens}</tbody></table></div>
      <p class="note">α は計算のあとで掛けた値。係数の下限は、基本の係数と足し合わせない別の見積もり。外出日の歩数の基本3,000歩は、国交省（2017）の外出先での歩行と、自動車での外出の歩数（Davis ほか 2011）による。</p>
    </section>`;
  $("#results-body").innerHTML = html;
  $("#t-csv").addEventListener("click", () => {
    const out = [["指標", ...RR.vehicles.flatMap((v) => [`${v}台 平均`, `${v}台 2.5%`, `${v}台 97.5%`])]];
    rows.forEach(([label, key]) => out.push([label, ...D.rows.flatMap((r) => { const x = realVal(r, key); return [x.mean, x.lo ?? "", x.hi ?? ""]; })]));
    const csv = out.map((r) => r.map((v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v)).join(",")).join("\r\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(["\ufeff" + csv], { type: "text/csv" }));
    a.download = `現実的な規模_${sc}_${lv}_${sv}.csv`;
    a.click();
    URL.revokeObjectURL(a.href);
    $("#t-msg").textContent = "保存しました";
  });
  $("#t-copy").addEventListener("click", () => copyTable(rows));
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

// ------------------------------------------------------------------ 町と住民
const P_LABEL = { A: "A 車を運転する", B: "B バス停まで歩ける", C: "C バス停まで歩けない", D: "D 家族が送迎する" };
const CAR = { self_drive: "自分で運転", family: "家族の送迎", none: "なし" };
const REASON = {
  too_far: "バス停が遠くて歩けない", no_feeder: "フィーダーが取れない", no_drt: "DRTが取れない",
  cannot_book: "予約ができない", no_return: "帰りの便がない", no_return_drt: "帰りのDRTがない",
  no_feeder_time: "乗り継ぎに間に合わない",
};
const reasonText = (r) => (r ? String(r).split("、").map((x) => {
  const [k, n] = x.split("×");
  return `${REASON[k] || k}${n ? ` ${n}回` : ""}`;
}).join("、") : "");

async function loadTown() {
  $("#town-map").src = "/api/figure?" + q({ folder: state.folder, key: "fig1_region", size: "slide_half", fmt: "png" });
  if (state.town) return;
  try {
    state.town = await api("/api/town?" + q({ folder: state.folder }));
  } catch (e) {
    $("#town-personas").innerHTML = `<p class="note">${esc(e.message)}</p>`;
    return;
  }
  const T = state.town;
  const tot = T.personas.find((r) => r.persona === "計");
  const facts = tot ? [...T.facts, { label: "65歳以上", value: F.int(tot["計"]) + "人" },
    { label: "DRTの対象", value: F.int((tot["DRTの対象（予約できる）"] || 0) + (tot["DRTの対象（予約できない）"] || 0)) + "人" }] : T.facts;
  $("#town-facts").innerHTML = facts.map((f) => `<div class="fact"><span class="note">${esc(f.label)}</span><b>${esc(f.value)}</b></div>`).join("");
  if (T.personas.length) {
    const head = `<tr><th scope="col" style="text-align:left">住民像</th><th scope="col">65〜74歳</th><th scope="col">75歳以上</th><th scope="col">計</th><th scope="col">割合</th><th scope="col">DRTの対象</th></tr>`;
    const body = T.personas.map((r) => {
      const tot = r.persona === "計";
      const drt = (r["DRTの対象（予約できる）"] || 0) + (r["DRTの対象（予約できない）"] || 0);
      return `<tr${tot ? ' class="hl"' : ""}><th scope="row"${tot ? ' style="font-weight:700"' : ""}>${esc(P_LABEL[r.persona] || r.persona)}</th>
        <td>${F.int(r["前期（65〜74歳）"])}</td><td>${F.int(r["後期（75歳以上）"])}</td><td>${F.int(r["計"])}</td>
        <td>${F.pct1(r["割合"])}</td><td>${drt ? F.int(drt) + "人" : "—"}${drt ? `<span class="ci">うち予約できない ${F.int(r["DRTの対象（予約できない）"])}人</span>` : ""}</td></tr>`;
    }).join("");
    $("#town-personas").innerHTML = `<table class="t"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  } else {
    $("#town-personas").innerHTML = `<p class="note">表1がまだできていません。「シナリオ実行」の「表と図を作り直す」で作れます。</p>`;
  }
  if (T.reps.length) {
    const scs = ["S0", "S1", "S2", "S3"];
    const head = `<tr><th scope="col" style="text-align:left;width:22%">住民像</th><th scope="col">年齢</th><th scope="col">中心部まで</th><th scope="col">枝道／歩ける距離</th><th scope="col">車</th>${scs.map((s) => `<th scope="col">${SC_NAME[s]}</th>`).join("")}</tr>`;
    const body = T.reps.map((r) => `<tr><th scope="row"><b>${esc(P_LABEL[r["住民像"]] || r["住民像"])}</b><span class="ci">住民ID ${r["住民ID"]}</span></th>
      <td>${esc(String(r["年齢階級"]).replace("以上", "歳以上").replace(/〜(\d+)$/, "〜$1歳"))}</td><td>${nf(1).format(r["中心部までの道路距離（km）"])}km</td>
      <td>${F.int(r["枝道の長さ（m）"])}m／${F.int(r["歩ける距離（m）"])}m</td><td>${CAR[r["車の利用"]] || esc(r["車の利用"])}</td>
      ${scs.map((s) => `<td><b>${F.int(r["中心部への外出日数 " + s])}日</b><span class="ci">${esc(reasonText(r["行けなかった理由 " + s]))}</span></td>`).join("")}</tr>`).join("");
    $("#town-reps").innerHTML = `<table class="t"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  } else {
    $("#town-reps").innerHTML = `<p class="note">代表の4人の表がまだできていません。</p>`;
  }
}

// ------------------------------------------------------------------ シナリオ実行
let runTimer = null;
const ago = (t) => {
  const m = Math.round((Date.now() / 1000 - t) / 60);
  return m < 1 ? "1分以内" : m < 60 ? `${m}分前` : `${Math.floor(m / 60)}時間${m % 60}分前`;
};
const clock = (t) => { const d = new Date(t * 1000); return `${d.getMonth() + 1}月${d.getDate()}日 ${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`; };
const dur = (s) => { const m = Math.floor(s / 60); return m < 60 ? `${m}分${Math.floor(s % 60)}秒` : `${Math.floor(m / 60)}時間${m % 60}分`; };

async function pollRun() {
  clearTimeout(runTimer);
  let job, pr;
  try {
    [job, pr] = await Promise.all([api("/api/job"), api("/api/progress?" + q({ folder: state.folder }))]);
  } catch (e) {
    $("#run-status").textContent = e.message;
    return;
  }
  const sel = $("#r-jobs");
  if (!sel.options.length) {
    for (let n = 1; n <= job.cpu; n++) sel.add(new Option(n === Math.max(1, Math.floor(job.cpu / 2)) ? `${n}（おすすめ）` : String(n), n));
    sel.value = String(Math.max(1, Math.floor(job.cpu / 2)));
  }
  $("#run-parts").innerHTML = pr.parts.map((p) => `<div class="part"><div class="part-top"><b>${p.name}</b><span>${F.int(p.done)} / ${F.int(p.total)} 件</span></div>
    <div class="meter"><i style="width:${p.total ? (p.done / p.total) * 100 : 0}%"></i></div></div>`).join("")
    || `<p class="note">この実験のフォルダには、まだ計算の予定がありません。</p>`;
  const st = $("#run-status");
  st.classList.toggle("on", job.running);
  const recent = pr.last_saved && Date.now() / 1000 - pr.last_saved < 600;
  state.otherRunning = !job.running && recent && pr.done < pr.total;
  if (job.running) st.textContent = `${job.what_name}の最中（${dur(Date.now() / 1000 - job.started)}）`;
  else if (pr.total && pr.done >= pr.total) st.textContent = "この実験はすべて済んでいます";
  else if (recent) st.textContent = `別の窓で計算が動いているようです（最後の保存 ${ago(pr.last_saved)}）`;
  else st.textContent = job.what && job.code != null ? `${job.what_name}が終わりました${job.code ? "（途中で止まりました）" : ""}` : "止まっています";
  ["#r-start", "#r-estimate", "#r-figures"].forEach((b) => { $(b).disabled = job.running; });
  $("#r-stop").disabled = !job.running;
  if (job.lines.length) $("#run-log").textContent = job.lines.join("\n");
  $("#run-summary").textContent = pr.summary_time
    ? `表と図を最後に作ったのは ${clock(pr.summary_time)}。${pr.last_saved > pr.summary_time ? "そのあと計算が進んでいるので、作り直すと新しい結果が入ります。" : ""}`
    : "まだ表と図を作っていません。";
  if (state.wasRunning && !job.running) { state.figs = []; state.town = state.sens = state.real = null; loadResults(); loadFolders().catch(() => {}); }
  state.wasRunning = job.running;
  if (state.tab === "run" || job.running) runTimer = setTimeout(pollRun, 3000);
}
async function startJob(what) {
  try {
    const r = await fetch("/api/job/start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ what, parts: $("#r-parts").value, method: $("#r-method").value, jobs: Number($("#r-jobs").value),
        new: $("#r-new").checked, folder: what === "figures" ? state.folder : "" }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
  } catch (e) {
    $("#run-status").textContent = e.message;
    return;
  }
  pollRun();
}
$("#r-start").addEventListener("click", () => {
  if (state.otherRunning && !confirm("別の窓で計算が動いているようです。同時に回すと同じ計算を二重にします。それでも始めますか？")) return;
  startJob($("#r-parts").value === "realistic" ? "realistic" : "run");
});
$("#r-estimate").addEventListener("click", () => startJob("estimate"));
$("#r-figures").addEventListener("click", () => startJob("figures"));
$("#r-stop").addEventListener("click", async () => { await fetch("/api/job/stop", { method: "POST" }); pollRun(); });

// ------------------------------------------------------------------ 感度分析
const S_COLORS = ["#6F8FCF", "#D2602C"];
async function loadSens() {
  if (!state.sens) {
    $("#sens-body").innerHTML = `<p class="note">読み込んでいます…</p>`;
    try { state.sens = await api("/api/sensitivity?" + q({ folder: state.folder })); } catch (e) {
      $("#sens-body").innerHTML = `<p class="note">${esc(e.message)}</p>`; return;
    }
  }
  renderSens();
}
["#s-sc", "#s-metric", "#s-order"].forEach((s) => $(s).addEventListener("change", renderSens));
function renderSens() {
  const S = state.sens, sc = $("#s-sc").value, m = $("#s-metric").value;
  const key = m === "sv" ? "町全体の医療費抑制額（万円/年）" : "閉じこもりの割合の変化（ポイント）";
  const fmt = m === "sv" ? (v) => nf(0).format(v) + "万円" : (v) => (v > 0 ? "+" : "") + nf(2).format(v) + "pt";
  const dfmt = m === "sv" ? (v) => (v > 0 ? "+" : v < 0 ? "−" : "±") + nf(0).format(Math.abs(v)) : (v) => (v > 0 ? "+" : v < 0 ? "−" : "±") + nf(2).format(Math.abs(v));
  const rows = S.rows.filter((r) => r["シナリオ"] === sc);
  const base = rows.find((r) => r["設定"] === "base10");
  const p = S.progress;
  if (!base) {
    $("#sens-body").innerHTML = `<div class="empty"><span class="h2">感度分析の結果はまだありません</span>
      <span class="note">${p ? `感度分析は ${F.int(p.done)} / ${F.int(p.total)} 件まで済んでいます。` : ""}計算が進んだら「シナリオ実行」の「表と図を作り直す」を押すと、ここに出ます。</span>
      <button class="btn" data-go="run">シナリオ実行へ</button></div>`;
    return;
  }
  const groups = [];
  rows.filter((r) => r["設定"] !== "base10").forEach((r) => {
    let g = groups.find((x) => x.param === r["パラメータ"]);
    if (!g) groups.push((g = { param: r["パラメータ"], name: r["名前"], vals: [] }));
    g.vals.push({ label: r["値"] + (r["参考"] ? "※" : ""), v: r[key], d: r[key] - base[key], meth: r["配車"], n: r["回数"] });
  });
  if ($("#s-order").value === "swing") groups.sort((a, b) => Math.max(...b.vals.map((x) => Math.abs(x.d || 0))) - Math.max(...a.vals.map((x) => Math.abs(x.d || 0))));
  const span = Math.max(1e-9, ...groups.flatMap((g) => g.vals.map((x) => Math.abs(x.d || 0))));
  const W = (d) => (Math.abs(d) / span) * 50;
  const body = groups.map((g) => `<div class="srow"><span class="sname">${esc(g.name)}</span><div class="svals">${g.vals.map((x, j) => {
    const left = x.d < 0 ? 50 - W(x.d) : 50;
    const bar = x.v == null ? "" : `<i class="b" style="left:${left}%;width:${W(x.d)}%;background:${S_COLORS[g.vals.length > 1 ? j : 1]}"></i>`;
    return `<div class="sv"><span class="lab">${esc(x.label)}</span><div class="strack"><i class="mid"></i>${bar}</div>
      <span class="num">${x.v == null ? "—" : fmt(x.v)}<small>${x.v == null ? "" : dfmt(x.d)}</small></span></div>`;
  }).join("")}</div></div>`).join("");
  const done = (p ? `感度分析は ${F.int(p.done)} / ${F.int(p.total)} 件まで済んだ時点の結果です。` : "") +
    (rows.some((r) => r["参考"]) ? "※ は、外出の頻度のキャリブレーションが許容差（±3ポイント）に収まらなかった設定で、参考値です。" : "");
  $("#sens-body").innerHTML = `<div class="kpis">
      <div class="kpi"><span class="k-label">基本の値（${sc} − S0、seed 1〜${F.int(base["回数"])}）</span>
        <span class="k-val">${m === "sv" ? nf(0).format(base[key]) + '<span class="k-unit">万円</span>' : (base[key] > 0 ? "+" : "") + nf(2).format(base[key]) + '<span class="k-unit">ポイント</span>'}</span>
        <span class="k-sub">${m === "sv" ? "町全体の医療費抑制額（年、係数0.065）" : "閉じこもりの割合の変化"}</span></div>
    </div>
    <section class="col">
      <div class="h2row"><h2 class="h2">設定を変えたときのずれ</h2><button class="link" data-fig="${sc === "S3" ? "fig8_tornado_S3" : "fig8b_tornado_S2"}">${sc === "S3" ? "図8" : "図8b"}として書き出す</button></div>
      <div class="legend"><span><i style="background:${S_COLORS[0]}"></i>下限側の値</span><span><i style="background:${S_COLORS[1]}"></i>上限側の値</span><span>縦の線が基本の値。右の数字は基本からのずれ</span></div>
      <div class="sens">${body}</div>
      <p class="note">${done}</p>
    </section>`;
}

// ------------------------------------------------------------------ 設定値
async function loadParams() {
  if (!state.params) {
    try { state.params = await api("/api/params"); } catch (e) { $("#params-body").innerHTML = `<p class="note">${esc(e.message)}</p>`; return; }
    const P = state.params;
    $("#p-sec").innerHTML = `<option value="">すべて</option>` + P.sections.map((s) => `<option value="${s.key}">${esc(s.name)}</option>`).join("");
    $("#p-status").innerHTML = `<option value="">すべて</option>` + Object.entries(P.status_names).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
  }
  renderParams();
}
["#p-sec", "#p-status"].forEach((s) => $(s).addEventListener("change", renderParams));
$("#p-q").addEventListener("input", renderParams);
const UNIT = { ratio: "", count: "", clock: "", none: "", option: "", min: "分", "step/day": "歩/日", m: "m", km: "km", iteration: "回",
  "yen/step/day": "円/歩", "s/person": "秒/人", person: "人", "km/h": "km/h", day: "日", vehicle: "台", "trip/direction/day": "便/日（片道）",
  "step/min": "歩/分", s: "秒", "request/vehicle/day": "件/台/日", percentage_point: "ポイント", "m/s": "m/秒", km2: "km²" };
function compact(v) {
  if (v == null) return "—";
  if (Array.isArray(v)) return v.map(compact).join("、");
  if (typeof v === "object") return Object.entries(v).map(([k, x]) => `${k}：${typeof x === "object" && x ? "（" + compact(x) + "）" : x}`).join("、");
  return String(v);
}
function showValue(v, unit) {
  if (v == null) return "—";
  if (typeof v === "object") return `<span class="obj">${esc(compact(v))}</span>`;
  const u = UNIT[unit] ?? unit;
  return esc(typeof v === "number" ? nf(Number.isInteger(v) ? 0 : Math.min(4, (String(v).split(".")[1] || "").length)).format(v) : v) + (u ? ` <span class="note">${esc(u)}</span>` : "");
}
function renderParams() {
  const P = state.params; if (!P) return;
  const sec = $("#p-sec").value, stt = $("#p-status").value, word = $("#p-q").value.trim().toLowerCase();
  const html = P.sections.filter((s) => !sec || s.key === sec).map((s) => {
    const items = s.items.filter((it) => (!stt || it.status === stt) && (!word || (it.key + it.source).toLowerCase().includes(word)));
    if (!items.length) return "";
    const body = items.map((it) => `<tr><th scope="row"><span class="key">${esc(it.key)}</span></th>
      <td class="v">${showValue(it.value, it.unit)}</td>
      <td><span class="chip ${it.status}">${esc(P.status_names[it.status] || it.status)}</span></td>
      <td class="src">${esc(it.source)}${it.range ? `<br>感度分析の範囲：${esc(Array.isArray(it.range) && it.range.length === 2 && it.range.every((x) => typeof x === "number") ? it.range.join("〜") : compact(it.range))}` : ""}</td></tr>`).join("");
    return `<h2 class="sec-h">${esc(s.name)}</h2><div class="t-wrap"><table class="t pt"><thead><tr>
      <th scope="col" style="width:18%">名前</th><th scope="col" style="width:26%;text-align:right">値</th><th scope="col" style="width:12%">状態</th><th scope="col">出典</th></tr></thead><tbody>${body}</tbody></table></div>`;
  }).join("");
  $("#params-body").innerHTML = (html || `<p class="note">合う設定値がありません。</p>`) +
    `<p class="note">configs/params.yaml（${esc(P.version)}）。値を変えるときはこのファイルを書き換えて、実験を新しいフォルダで回し直します。</p>`;
}

// ------------------------------------------------------------------ はじめ
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

(async function start() {
  try {
    await loadFolders();
  } catch (e) {
    $("#engine").textContent = "計算エンジンにつながりません";
  }
  showTab(location.hash.slice(1) || "results");
  loadResults();
})();
