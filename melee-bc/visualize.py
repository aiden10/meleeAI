"""Generate a self-contained, offline interactive HTML dashboard for BC (Phases A/B/C) and RL metrics.

Usage:
    python visualize.py                    # writes dashboard.html
    python visualize.py --open             # writes and opens in default browser
    python visualize.py --out my_dash.html # custom output path

Supported inputs under state/:
    - metrics.csv                 (v1 incremental GRU batch metrics + CPU evals)
    - full_train_v1_metrics.csv   (Phase A v1 cosine full-epoch metrics)
    - full_train_v2_metrics.csv   (Phase B v2 stateful GRU metrics)
    - pretrain_metrics.csv        (Phase C multi-character pretraining metrics)
    - finetune_metrics.csv        (Phase C Ganondorf fine-tuning metrics)
    - *_benchmark.json            (Phase A / B / C / RL multi-match CPU benchmarks)
    - rl_metrics.csv              (RL training curve: step/episode, reward/mean_return, win_rate,
                                   stocks_taken, stocks_lost, damage_dealt, damage_taken,
                                   self_destructs, policy_loss, value_loss, entropy, kl_div)
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import webbrowser
from pathlib import Path
from typing import Any, Dict, List


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: Dict[str, Any] = {}
            for k, v in raw.items():
                if k is None:
                    continue
                if v is None or v == "":
                    row[k] = None
                else:
                    try:
                        num = float(v)
                        row[k] = int(num) if num.is_integer() and "." not in v and "e" not in v.lower() else num
                    except ValueError:
                        row[k] = v
            rows.append(row)
    return rows


def _read_benchmarks(state_dir: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for p in sorted(state_dir.glob("*_benchmark.json")):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        phase_label = p.stem.replace("_benchmark", "").replace("_", " ").upper()
        if isinstance(data, dict) and "summary" in data:
            entries.append({"phase": phase_label, "mode": "default", "summary": data["summary"], "matches": data.get("matches", [])})
        elif isinstance(data, dict):
            for mode_name, val in data.items():
                if isinstance(val, dict) and "summary" in val:
                    entries.append(
                        {
                            "phase": phase_label,
                            "mode": mode_name,
                            "summary": val["summary"],
                            "matches": val.get("matches", []),
                        }
                    )
    return entries


def collect_data(state_dir: Path) -> Dict[str, Any]:
    bc_runs = [
        ("Phase A (v1 Cosine)", "#60a5fa", state_dir / "full_train_v1_metrics.csv"),
        ("Phase B (v2 Stateful)", "#34d399", state_dir / "full_train_v2_metrics.csv"),
        ("Phase C (Multi-Char Pretrain)", "#f59e0b", state_dir / "pretrain_metrics.csv"),
        ("Phase C (Ganon Fine-Tune)", "#f472b6", state_dir / "finetune_metrics.csv"),
    ]
    full_runs = []
    for label, color, path in bc_runs:
        rows = _read_csv(path)
        if rows:
            full_runs.append({"label": label, "color": color, "file": path.name, "rows": rows})

    return {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "incremental": _read_csv(state_dir / "metrics.csv"),
        "full_runs": full_runs,
        "benchmarks": _read_benchmarks(state_dir),
        "rl": _read_csv(state_dir / "rl_metrics.csv"),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Melee AI Training Dashboard (BC &amp; RL)</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a26;
    --panel-border: #223047;
    --text: #e5edf8;
    --muted: #8fa3bf;
    --accent: #38bdf8;
    --good: #34d399;
    --warn: #f59e0b;
    --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    padding: 20px 28px;
    border-bottom: 1px solid var(--panel-border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    background: #0e1420;
  }
  header h1 { margin: 0; font-size: 20px; font-weight: 600; }
  header .sub { color: var(--muted); font-size: 13px; }
  .tabs { display: flex; gap: 8px; }
  .tab-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--panel-border);
    padding: 8px 16px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 500;
  }
  .tab-btn.active { background: #1d2c44; color: var(--text); border-color: var(--accent); }
  main { max-width: 1380px; margin: 0 auto; padding: 22px 24px 48px; }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-bottom: 22px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .kpi .label { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .val { font-size: 24px; font-weight: 700; margin-top: 4px; }
  .kpi .detail { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(560px, 1fr));
    gap: 18px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--panel-border);
    border-radius: 10px;
    padding: 16px 18px;
  }
  .card.wide { grid-column: 1 / -1; }
  .card h2 { margin: 0 0 4px; font-size: 15px; font-weight: 600; }
  .card .desc { margin: 0 0 12px; font-size: 12px; color: var(--muted); }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 8px; font-size: 12px; color: var(--muted); }
  .legend-item { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
  .chart-wrap { position: relative; width: 100%; }
  svg { width: 100%; height: auto; display: block; overflow: visible; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(11, 15, 23, 0.96);
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 8px 10px;
    border-radius: 6px;
    font-size: 12px;
    white-space: nowrap;
    z-index: 100;
    display: none;
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 8px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--panel-border); text-align: right; }
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  tr:hover td { background: rgba(56, 189, 248, 0.05); }
  .section { display: none; }
  .section.active { display: block; }
  .empty {
    padding: 28px;
    text-align: center;
    color: var(--muted);
    background: rgba(255,255,255,0.02);
    border: 1px dashed var(--panel-border);
    border-radius: 8px;
    font-size: 13px;
  }
  code { background: #0d131d; padding: 2px 6px; border-radius: 4px; color: var(--accent); font-size: 12px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>SSBM Ganondorf AI — Training &amp; Benchmark Dashboard</h1>
    <div class="sub">Generated <span id="gen-time"></span> &middot; Re-run <code>python visualize.py</code> anytime to refresh</div>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('bc', this)">Behavioral Cloning</button>
    <button class="tab-btn" onclick="showTab('bench', this)">CPU Benchmarks</button>
    <button class="tab-btn" onclick="showTab('rl', this)">Reinforcement Learning</button>
  </div>
</header>

<main>
  <div class="kpis" id="kpi-row"></div>

  <section id="tab-bc" class="section active">
    <div class="grid">
      <div class="card">
        <h2>Full-Epoch Validation Loss (Phases A / B / C)</h2>
        <p class="desc">Lower is better &middot; Locked 10% Ganondorf validation split</p>
        <div class="legend" id="leg-val-loss"></div>
        <div class="chart-wrap" id="chart-val-loss"></div>
      </div>
      <div class="card">
        <h2>Button Macro F1 &amp; Non-Neutral Stick Accuracy</h2>
        <p class="desc">Solid = Button Macro F1, Dashed = Non-Neutral Stick Acc</p>
        <div class="legend" id="leg-acc-f1"></div>
        <div class="chart-wrap" id="chart-acc-f1"></div>
      </div>
      <div class="card">
        <h2>v1 Incremental Batches — Train vs. Val Loss</h2>
        <p class="desc">48 incremental 50-replay batches (state/metrics.csv)</p>
        <div class="legend" id="leg-inc-loss"></div>
        <div class="chart-wrap" id="chart-inc-loss"></div>
      </div>
      <div class="card">
        <h2>v1 Incremental Batches — Stick Acc &amp; Button F1</h2>
        <p class="desc">Validation non-neutral stick accuracy and button macro F1</p>
        <div class="legend" id="leg-inc-acc"></div>
        <div class="chart-wrap" id="chart-inc-acc"></div>
      </div>
    </div>
  </section>

  <section id="tab-bench" class="section">
    <div class="grid">
      <div class="card">
        <h2>Avg Damage Dealt vs. Taken (5-Match Lv.3 Marth)</h2>
        <p class="desc">Higher Damage Dealt and lower Damage Taken = stronger neutral</p>
        <div class="legend" id="leg-bench-dmg"></div>
        <div class="chart-wrap" id="chart-bench-dmg"></div>
      </div>
      <div class="card">
        <h2>Avg Stocks Taken, Self-Destructs &amp; Air-Dodges/min</h2>
        <p class="desc">Tracks recovery stability and stray air-dodge reduction</p>
        <div class="legend" id="leg-bench-sd"></div>
        <div class="chart-wrap" id="chart-bench-sd"></div>
      </div>
      <div class="card wide">
        <h2>All Benchmark Runs</h2>
        <div id="bench-table"></div>
      </div>
    </div>
  </section>

  <section id="tab-rl" class="section">
    <div id="rl-content"></div>
  </section>
</main>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;

document.getElementById("gen-time").textContent = DATA.generated_at;

function showTab(name, btn) {
  document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  document.getElementById("tab-" + name).classList.add("active");
  btn.classList.add("active");
}

const tooltip = document.getElementById("tooltip");
function showTip(evt, html) {
  tooltip.innerHTML = html;
  tooltip.style.display = "block";
  tooltip.style.left = Math.min(window.innerWidth - 260, evt.clientX + 14) + "px";
  tooltip.style.top = Math.max(10, evt.clientY - 12) + "px";
}
function hideTip() { tooltip.style.display = "none"; }

function renderLegend(elId, items) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.innerHTML = items.map(it =>
    `<span class="legend-item"><span class="swatch" style="background:${it.color};${it.dashed ? 'border:1px dashed #fff;background:transparent;border-color:'+it.color : ''}"></span>${it.label}</span>`
  ).join("");
}

function renderLineChart(containerId, seriesList, opts = {}) {
  const el = document.getElementById(containerId);
  const validSeries = seriesList.filter(s => s.points && s.points.length > 0);
  if (!validSeries.length) {
    el.innerHTML = `<div class="empty">No data logged yet.</div>`;
    return;
  }
  const W = 600, H = 260, padL = 52, padR = 18, padT = 14, padB = 34;
  const allX = validSeries.flatMap(s => s.points.map(p => p.x));
  const allY = validSeries.flatMap(s => s.points.map(p => p.y));
  let minX = Math.min(...allX), maxX = Math.max(...allX);
  let minY = opts.minY !== undefined ? opts.minY : Math.min(...allY);
  let maxY = opts.maxY !== undefined ? opts.maxY : Math.max(...allY);
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 0.1; maxY += 0.1; }
  const yPad = (maxY - minY) * 0.08;
  if (opts.minY === undefined) minY = Math.max(0, minY - yPad);
  if (opts.maxY === undefined) maxY = maxY + yPad;

  const sx = x => padL + ((x - minX) / (maxX - minX)) * (W - padL - padR);
  const sy = y => H - padB - ((y - minY) / (maxY - minY)) * (H - padT - padB);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * (H - padT - padB);
    const val = maxY - (i / 4) * (maxY - minY);
    grid += `<line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="#223047" stroke-dasharray="3,3" />`;
    grid += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" fill="#8fa3bf" font-size="11">${val.toFixed(opts.yDecimals ?? 2)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const gx = padL + (i / 4) * (W - padL - padR);
    const xv = minX + (i / 4) * (maxX - minX);
    grid += `<text x="${gx}" y="${H - 12}" text-anchor="middle" fill="#8fa3bf" font-size="11">${Math.round(xv)}</text>`;
  }
  if (opts.xLabel) {
    grid += `<text x="${(padL + W - padR)/2}" y="${H - 1}" text-anchor="middle" fill="#64748b" font-size="10">${opts.xLabel}</text>`;
  }

  let paths = "";
  let dots = "";
  validSeries.forEach((s, si) => {
    const d = s.points.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    const dash = s.dashed ? `stroke-dasharray="6,4"` : "";
    paths += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2" ${dash} />`;
    const step = s.points.length > 60 ? Math.ceil(s.points.length / 40) : 1;
    s.points.forEach((p, idx) => {
      if (idx % step !== 0 && idx !== s.points.length - 1) return;
      const tip = `<b>${s.label}</b><br>${opts.xName || "x"}: ${p.x}<br>value: ${p.y.toFixed(4)}${p.extra ? "<br>" + p.extra : ""}`;
      dots += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.6" fill="${s.color}" stroke="#0b0f17" stroke-width="1"
        onmousemove='showTip(event, ${JSON.stringify(tip)})' onmouseleave="hideTip()" style="cursor:pointer" />`;
    });
  });

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${paths}${dots}</svg>`;
}

function renderGroupedBars(containerId, categories, seriesList) {
  const el = document.getElementById(containerId);
  if (!categories.length) {
    el.innerHTML = `<div class="empty">No benchmark data yet.</div>`;
    return;
  }
  const W = 600, H = 260, padL = 46, padR = 16, padT = 16, padB = 56;
  const maxY = Math.max(1, ...seriesList.flatMap(s => s.values)) * 1.15;
  const sy = y => H - padB - (y / maxY) * (H - padT - padB);
  const groupW = (W - padL - padR) / categories.length;
  const barW = Math.min(28, (groupW * 0.72) / seriesList.length);

  let grid = "";
  for (let i = 0; i <= 4; i++) {
    const gy = padT + (i / 4) * (H - padT - padB);
    const val = maxY - (i / 4) * maxY;
    grid += `<line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="#223047" stroke-dasharray="3,3" />`;
    grid += `<text x="${padL - 8}" y="${gy + 4}" text-anchor="end" fill="#8fa3bf" font-size="11">${val.toFixed(val >= 10 ? 0 : 1)}</text>`;
  }

  let bars = "";
  categories.forEach((cat, ci) => {
    const gx = padL + ci * groupW + groupW / 2;
    const totalW = barW * seriesList.length + 3 * (seriesList.length - 1);
    seriesList.forEach((s, si) => {
      const v = s.values[ci] || 0;
      const bx = gx - totalW / 2 + si * (barW + 3);
      const by = sy(v);
      const bh = Math.max(1, (H - padB) - by);
      const tip = `<b>${cat}</b><br>${s.label}: ${v.toFixed(2)}`;
      bars += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}"
        onmousemove='showTip(event, ${JSON.stringify(tip)})' onmouseleave="hideTip()" style="cursor:pointer" />`;
    });
    const shortCat = cat.length > 18 ? cat.slice(0, 17) + "…" : cat;
    bars += `<text x="${gx.toFixed(1)}" y="${H - 36}" text-anchor="middle" fill="#9fb2cc" font-size="10" transform="rotate(-14 ${gx.toFixed(1)} ${H - 36})">${shortCat}</text>`;
  });

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${bars}</svg>`;
}

// --- KPIs ---
(function buildKPIs() {
  let bestVal = null, bestValLabel = "";
  let bestF1 = null, bestF1Label = "";
  DATA.full_runs.forEach(r => {
    r.rows.forEach(row => {
      if (row.val_loss_total != null && (bestVal === null || row.val_loss_total < bestVal)) {
        bestVal = row.val_loss_total; bestValLabel = `${r.label} ep ${row.epoch}`;
      }
      if (row.val_button_macro_f1 != null && (bestF1 === null || row.val_button_macro_f1 > bestF1)) {
        bestF1 = row.val_button_macro_f1; bestF1Label = `${r.label} ep ${row.epoch}`;
      }
    });
  });

  let bestDmg = null, bestDmgLabel = "", bestStocks = null, bestStocksLabel = "";
  DATA.benchmarks.forEach(b => {
    const s = b.summary;
    if (s.damage_dealt != null && (bestDmg === null || s.damage_dealt > bestDmg)) {
      bestDmg = s.damage_dealt; bestDmgLabel = `${b.phase} (${b.mode})`;
    }
    if (s.stocks_taken != null && (bestStocks === null || s.stocks_taken > bestStocks)) {
      bestStocks = s.stocks_taken; bestStocksLabel = `${b.phase} (${b.mode})`;
    }
  });

  const rlLast = DATA.rl.length ? DATA.rl[DATA.rl.length - 1] : null;
  const kpis = [
    { label: "Best Val Loss", val: bestVal !== null ? bestVal.toFixed(4) : "—", detail: bestValLabel || "No full-train runs" },
    { label: "Best Button Macro F1", val: bestF1 !== null ? (bestF1 * 100).toFixed(1) + "%" : "—", detail: bestF1Label || "No full-train runs" },
    { label: "Best Avg Damage (CPU)", val: bestDmg !== null ? bestDmg.toFixed(1) : "—", detail: bestDmgLabel || "No benchmarks" },
    { label: "Best Avg Stocks (CPU)", val: bestStocks !== null ? bestStocks.toFixed(2) : "—", detail: bestStocksLabel || "No benchmarks" },
    { label: "RL Episodes / Steps", val: rlLast ? String(rlLast.step ?? rlLast.episode ?? DATA.rl.length) : "Ready", detail: rlLast ? `win_rate=${((rlLast.win_rate || 0)*100).toFixed(1)}%` : "Drop state/rl_metrics.csv to plot" },
  ];
  document.getElementById("kpi-row").innerHTML = kpis.map(k =>
    `<div class="kpi"><div class="label">${k.label}</div><div class="val">${k.val}</div><div class="detail">${k.detail}</div></div>`
  ).join("");
})();

// --- BC Charts ---
(function buildBC() {
  const valLossSeries = DATA.full_runs.map(r => ({
    label: r.label,
    color: r.color,
    points: r.rows.filter(x => x.val_loss_total != null).map(x => ({
      x: x.epoch, y: x.val_loss_total, extra: `train_loss=${(x.train_loss_total ?? 0).toFixed(4)}, lr=${(x.lr ?? 0).toExponential(1)}`
    })),
  }));
  renderLegend("leg-val-loss", valLossSeries);
  renderLineChart("chart-val-loss", valLossSeries, { xName: "epoch", xLabel: "Epoch" });

  const accF1Series = [];
  DATA.full_runs.forEach(r => {
    accF1Series.push({
      label: r.label + " (Btn F1)",
      color: r.color,
      dashed: false,
      points: r.rows.filter(x => x.val_button_macro_f1 != null).map(x => ({ x: x.epoch, y: x.val_button_macro_f1 })),
    });
    accF1Series.push({
      label: r.label + " (Stick NN)",
      color: r.color,
      dashed: true,
      points: r.rows.filter(x => x.val_main_acc_non_neutral != null).map(x => ({ x: x.epoch, y: x.val_main_acc_non_neutral })),
    });
  });
  renderLegend("leg-acc-f1", DATA.full_runs.map(r => ({ label: r.label, color: r.color })));
  renderLineChart("chart-acc-f1", accF1Series, { xName: "epoch", xLabel: "Epoch", minY: 0.4, maxY: 1.0 });

  const inc = DATA.incremental;
  const incLoss = [
    { label: "Train Loss", color: "#38bdf8", points: inc.filter(r => r.train_loss_total != null).map(r => ({ x: r.batch_id, y: r.train_loss_total })) },
    { label: "Val Loss", color: "#34d399", points: inc.filter(r => r.val_loss_total != null).map(r => ({ x: r.batch_id, y: r.val_loss_total })) },
  ];
  renderLegend("leg-inc-loss", incLoss);
  renderLineChart("chart-inc-loss", incLoss, { xName: "batch", xLabel: "Batch ID (50 replays/batch)" });

  const incAcc = [
    { label: "Val Stick Acc (Non-Neutral)", color: "#a78bfa", points: inc.filter(r => r.val_main_acc_non_neutral != null).map(r => ({ x: r.batch_id, y: r.val_main_acc_non_neutral })) },
    { label: "Val Button Macro F1", color: "#f59e0b", points: inc.filter(r => r.val_button_macro_f1 != null).map(r => ({ x: r.batch_id, y: r.val_button_macro_f1 })) },
  ];
  renderLegend("leg-inc-acc", incAcc);
  renderLineChart("chart-inc-acc", incAcc, { xName: "batch", xLabel: "Batch ID", minY: 0, maxY: 1.0 });
})();

// --- Benchmarks ---
(function buildBench() {
  const b = DATA.benchmarks;
  const cats = b.map(x => `${x.phase}: ${x.mode}`);
  const dmgSeries = [
    { label: "Damage Dealt", color: "#34d399", values: b.map(x => x.summary.damage_dealt || 0) },
    { label: "Damage Taken", color: "#f87171", values: b.map(x => x.summary.damage_taken || 0) },
  ];
  renderLegend("leg-bench-dmg", dmgSeries);
  renderGroupedBars("chart-bench-dmg", cats, dmgSeries);

  const sdSeries = [
    { label: "Stocks Taken", color: "#38bdf8", values: b.map(x => x.summary.stocks_taken || 0) },
    { label: "Self-Destructs", color: "#f59e0b", values: b.map(x => x.summary.self_destructs || 0) },
    { label: "Air-Dodges/min", color: "#a78bfa", values: b.map(x => x.summary.air_dodges_per_min || 0) },
  ];
  renderLegend("leg-bench-sd", sdSeries);
  renderGroupedBars("chart-bench-sd", cats, sdSeries);

  const tbl = document.getElementById("bench-table");
  if (!b.length) {
    tbl.innerHTML = `<div class="empty">No benchmark files found under state/*_benchmark.json.</div>`;
    return;
  }
  tbl.innerHTML = `<table>
    <thead><tr>
      <th>Phase</th><th>Mode</th><th>Matches</th><th>Stocks (T-L)</th><th>Win Rate</th>
      <th>Dmg Dealt</th><th>Dmg Taken</th><th>SDs</th><th>AD/min</th><th>Avg Frames</th><th>Speed</th>
    </tr></thead>
    <tbody>${b.map(x => {
      const s = x.summary;
      return `<tr>
        <td>${x.phase}</td><td><code>${x.mode}</code></td><td>${s.num_matches ?? "—"}</td>
        <td>${(s.stocks_taken ?? 0).toFixed(2)} - ${(s.stocks_lost ?? 0).toFixed(2)}</td>
        <td>${((s.win_rate ?? 0) * 100).toFixed(1)}%</td>
        <td style="color:var(--good);font-weight:600">${(s.damage_dealt ?? 0).toFixed(1)}</td>
        <td>${(s.damage_taken ?? 0).toFixed(1)}</td>
        <td>${(s.self_destructs ?? 0).toFixed(2)}</td>
        <td>${(s.air_dodges_per_min ?? 0).toFixed(2)}</td>
        <td>${Math.round(s.avg_match_frames ?? 0)}</td>
        <td>${(s.avg_speed_x ?? 0).toFixed(1)}x</td>
      </tr>`;
    }).join("")}</tbody>
  </table>`;
})();

// --- RL Tab ---
(function buildRL() {
  const rl = DATA.rl;
  const host = document.getElementById("rl-content");
  if (!rl.length) {
    host.innerHTML = `<div class="card"><div class="empty">
      <h2 style="margin-top:0;color:var(--text)">Reinforcement Learning Dashboard Ready</h2>
      <p>No <code>state/rl_metrics.csv</code> found yet. Once RL training starts writing rows with columns such as:</p>
      <p><code>step,episode,reward,win_rate,stocks_taken,stocks_lost,damage_dealt,damage_taken,self_destructs,policy_loss,value_loss,entropy,kl_div</code></p>
      <p>re-run <code>python visualize.py</code> and this tab will automatically render reward, win rate, combat/SD, and PPO diagnostic curves.</p>
    </div></div>`;
    return;
  }
  host.innerHTML = `<div class="grid">
    <div class="card">
      <h2>RL Mean Return &amp; Win Rate</h2>
      <div class="legend" id="leg-rl-ret"></div>
      <div class="chart-wrap" id="chart-rl-ret"></div>
    </div>
    <div class="card">
      <h2>RL Stocks Taken, Stocks Lost &amp; Self-Destructs</h2>
      <div class="legend" id="leg-rl-stocks"></div>
      <div class="chart-wrap" id="chart-rl-stocks"></div>
    </div>
    <div class="card">
      <h2>RL Damage Dealt vs. Damage Taken</h2>
      <div class="legend" id="leg-rl-dmg"></div>
      <div class="chart-wrap" id="chart-rl-dmg"></div>
    </div>
    <div class="card">
      <h2>PPO Diagnostics (Policy Loss, Value Loss, Entropy, KL)</h2>
      <div class="legend" id="leg-rl-ppo"></div>
      <div class="chart-wrap" id="chart-rl-ppo"></div>
    </div>
  </div>`;

  const xKey = rl[0].step != null ? "step" : (rl[0].episode != null ? "episode" : "update");
  const getSeries = (key, label, color, dashed = false) => ({
    label, color, dashed,
    points: rl.filter(r => r[key] != null).map((r, i) => ({ x: r[xKey] ?? i, y: r[key] })),
  });

  const retSeries = [
    getSeries("reward", "Mean Reward", "#34d399"),
    getSeries("mean_return", "Mean Return", "#34d399"),
    getSeries("win_rate", "Win Rate", "#38bdf8", true),
  ].filter(s => s.points.length);
  renderLegend("leg-rl-ret", retSeries);
  renderLineChart("chart-rl-ret", retSeries, { xName: xKey, xLabel: xKey });

  const stSeries = [
    getSeries("stocks_taken", "Stocks Taken", "#34d399"),
    getSeries("stocks_lost", "Stocks Lost", "#f87171"),
    getSeries("self_destructs", "Self-Destructs", "#f59e0b", true),
  ].filter(s => s.points.length);
  renderLegend("leg-rl-stocks", stSeries);
  renderLineChart("chart-rl-stocks", stSeries, { xName: xKey, xLabel: xKey, minY: 0, maxY: 4.2 });

  const dmgSeries = [
    getSeries("damage_dealt", "Damage Dealt", "#34d399"),
    getSeries("damage_taken", "Damage Taken", "#f87171"),
  ].filter(s => s.points.length);
  renderLegend("leg-rl-dmg", dmgSeries);
  renderLineChart("chart-rl-dmg", dmgSeries, { xName: xKey, xLabel: xKey, minY: 0 });

  const ppoSeries = [
    getSeries("policy_loss", "Policy Loss", "#38bdf8"),
    getSeries("value_loss", "Value Loss", "#a78bfa"),
    getSeries("entropy", "Entropy", "#34d399", true),
    getSeries("kl_div", "KL Div", "#f59e0b", true),
  ].filter(s => s.points.length);
  renderLegend("leg-rl-ppo", ppoSeries);
  renderLineChart("chart-rl-ppo", ppoSeries, { xName: xKey, xLabel: xKey });
})();
</script>
</body>
</html>
"""


def build_dashboard(state_dir: Path, out_path: Path) -> Path:
    data = collect_data(state_dir)
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data))
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build interactive HTML dashboard for Melee BC & RL metrics.")
    parser.add_argument("--state-dir", type=Path, default=Path(__file__).resolve().parent / "state")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "dashboard.html")
    parser.add_argument("--open", action="store_true", help="Open generated dashboard in default web browser.")
    args = parser.parse_args()

    out = build_dashboard(args.state_dir.resolve(), args.out.resolve())
    print(f"Dashboard written to: {out}")
    if args.open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
