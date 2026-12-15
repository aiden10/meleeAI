"""Generate a clean, offline, Tufte-inspired HTML training report for BC (Phases A/B/C) and RL.

Usage:
    python visualize.py                    # writes dashboard.html
    python visualize.py --open             # writes and opens in default browser
    python visualize.py --out report.html  # custom output path

Reads from state/:
    - metrics.csv                 (v1 incremental GRU batches + CPU evals)
    - full_train_v1_metrics.csv   (Phase A v1 cosine full-epoch run)
    - full_train_v2_metrics.csv   (Phase B v2 stateful GRU run)
    - pretrain_metrics.csv        (Phase C multi-character pretraining)
    - finetune_metrics.csv        (Phase C Ganondorf fine-tuning)
    - *_benchmark.json            (Phase A / B / C / RL multi-match CPU benchmarks)
    - rl_metrics.csv              (RL run: step/episode, reward/mean_return, win_rate,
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
        phase_label = p.stem.replace("_benchmark", "").replace("_", " ").title()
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
    # Restrained dark-mode editorial palette: neutral grays for older baselines, off-white for v2, warm terracotta for latest active phase
    bc_runs = [
        ("Phase A · v1 Cosine", "#73716a", False, state_dir / "full_train_v1_metrics.csv"),
        ("Phase B · v2 Stateful", "#e8e6e1", False, state_dir / "full_train_v2_metrics.csv"),
        ("Phase C · Pretrain", "#d49448", True, state_dir / "pretrain_metrics.csv"),
        ("Phase C · Ganon FT", "#e05a3a", False, state_dir / "finetune_metrics.csv"),
        ("v3 · Pretrain (384)", "#5da5e8", True, state_dir / "v3_pretrain_metrics.csv"),
        ("v3 · Ganon FT (384)", "#4ea87f", False, state_dir / "v3_finetune_metrics.csv"),
    ]
    full_runs = []
    for label, color, dashed, path in bc_runs:
        rows = _read_csv(path)
        if rows:
            full_runs.append({"label": label, "color": color, "dashed": dashed, "file": path.name, "rows": rows})

    return {
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "incremental": _read_csv(state_dir / "metrics.csv"),
        "full_runs": full_runs,
        "benchmarks": _read_benchmarks(state_dir),
        "rl": _read_csv(state_dir / "rl_metrics.csv"),
        "rl_league": _read_csv(state_dir / "rl_league_metrics.csv"),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Ganondorf AI — Training Log</title>
<style>
  :root {
    --bg: #111110;
    --ink: #eae8e3;
    --ink-2: #a09d95;
    --ink-3: #6e6c65;
    --rule: #252420;
    --grid: #1c1b18;
    --signal: #e05a3a;
    --sage: #4ea87f;
    --sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
  body { font-size: 14px; line-height: 1.5; font-variant-numeric: tabular-nums; }

  .page { max-width: 1120px; margin: 0 auto; padding: 36px 28px 72px; }

  /* Clean header — no boxes, just alignment and a hairline */
  .masthead {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px 24px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--rule);
  }
  .masthead h1 { margin: 0; font-size: 18px; font-weight: 600; letter-spacing: -0.015em; }
  .masthead .meta { font-size: 12px; color: var(--ink-3); }

  /* Underline navigation — no pill buttons */
  .nav {
    display: flex;
    gap: 24px;
    border-bottom: 1px solid var(--rule);
    margin-bottom: 26px;
  }
  .nav button {
    background: none;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 11px 0 9px;
    margin-bottom: -1px;
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 500;
    color: var(--ink-3);
    cursor: pointer;
    transition: color 0.12s ease;
  }
  .nav button:hover { color: var(--ink); }
  .nav button.active { color: var(--ink); border-bottom-color: var(--signal); }

  /* Compact plain summary list — no cards or boxes */
  .summary-list {
    list-style: none;
    margin: 0 0 32px;
    padding: 0;
    max-width: 560px;
  }
  .summary-list li {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    padding: 6px 0;
    border-bottom: 1px solid var(--rule);
    font-size: 13px;
  }
  .summary-list .lbl { color: var(--ink-2); }
  .summary-list .val-wrap { display: flex; align-items: baseline; gap: 10px; }
  .summary-list .val { font-weight: 600; color: var(--ink); }
  .summary-list .val.signal { color: var(--signal); }
  .summary-list .ctx { font-size: 12px; color: var(--ink-3); }

  /* Open whitespace layout — zero cards */
  .view { display: none; }
  .view.active { display: block; }
  .row {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 40px 48px;
    margin-bottom: 44px;
  }
  @media (max-width: 860px) { .row { grid-template-columns: 1fr; } }
  .row.single { grid-template-columns: 1fr; }

  .figure { padding: 0; }
  .figure h2 { margin: 0 0 2px; font-size: 14px; font-weight: 600; letter-spacing: -0.01em; color: var(--ink); }
  .figure .caption { margin: 0 0 16px; font-size: 12px; color: var(--ink-3); }
  .chart { width: 100%; position: relative; }
  svg { width: 100%; height: auto; display: block; overflow: visible; }
  .tick { font-family: var(--sans); font-size: 11px; fill: var(--ink-3); font-variant-numeric: tabular-nums; }
  .direct-label { font-family: var(--sans); font-size: 11px; font-weight: 500; font-variant-numeric: tabular-nums; }

  /* Clean borderless dark table */
  table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
  thead th {
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-3);
    padding: 8px 12px 8px 0;
    border-bottom: 1px solid var(--ink-3);
    text-align: right;
  }
  tbody td {
    padding: 9px 12px 9px 0;
    border-bottom: 1px solid var(--rule);
    text-align: right;
    color: var(--ink);
  }
  th:nth-child(1), td:nth-child(1), th:nth-child(2), td:nth-child(2) { text-align: left; }
  td:nth-child(2) { color: var(--ink-2); }
  tbody tr:hover td { background: rgba(255, 255, 255, 0.025); }
  .num-good { color: var(--sage); font-weight: 600; }
  .num-signal { color: var(--signal); font-weight: 600; }

  .empty {
    padding: 20px 0;
    color: var(--ink-2);
    font-size: 13px;
    max-width: 680px;
  }
  .empty code {
    font-family: var(--sans);
    font-weight: 500;
    color: var(--ink);
    background: var(--grid);
    padding: 1px 6px;
    border-radius: 3px;
  }

  .tip {
    position: fixed;
    pointer-events: none;
    background: #1f1e1b;
    border: 1px solid var(--rule);
    color: var(--ink);
    padding: 6px 10px;
    font-family: var(--sans);
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    line-height: 1.45;
    display: none;
    z-index: 50;
    white-space: nowrap;
  }
</style>
</head>
<body>
<div class="page">
  <header class="masthead">
    <h1>SSBM Ganondorf &mdash; Behavioral Cloning &amp; RL Log</h1>
    <div class="meta">Updated <span id="gen-time"></span> &middot; python visualize.py</div>
  </header>

  <nav class="nav">
    <button class="active" onclick="setView('bc', this)">Behavioral Cloning</button>
    <button onclick="setView('bench', this)">CPU Benchmarks</button>
    <button onclick="setView('rl', this)">Reinforcement Learning</button>
  </nav>

  <ul class="summary-list" id="summary-list"></ul>

  <section id="view-bc" class="view active">
    <div class="row">
      <div class="figure">
        <h2>Validation Loss by Epoch</h2>
        <p class="caption">Total loss on the locked 10% Ganondorf split (lower is better)</p>
        <div class="chart" id="c-val-loss"></div>
      </div>
      <div class="figure">
        <h2>Button Macro F1 by Epoch</h2>
        <p class="caption">5-button macro F1 at threshold 0.50 (higher is better)</p>
        <div class="chart" id="c-btn-f1"></div>
      </div>
    </div>
    <div class="row">
      <div class="figure">
        <h2>Non-Neutral Main Stick Accuracy</h2>
        <p class="caption">v1 used 17 stick classes; Phases B &amp; C use 37 symmetric clusters</p>
        <div class="chart" id="c-stick-nn"></div>
      </div>
      <div class="figure">
        <h2>v1 Incremental Batches (0&ndash;47)</h2>
        <p class="caption">Solid = validation loss, dashed = training loss across 50-replay batches</p>
        <div class="chart" id="c-inc-loss"></div>
      </div>
    </div>
  </section>

  <section id="view-bench" class="view">
    <div class="row">
      <div class="figure">
        <h2>Average Damage Dealt vs. Taken</h2>
        <p class="caption">5-match Lv.3 Marth evaluation across BF, FD, and Yoshi's Story (sage = dealt, gray = taken)</p>
        <div class="chart" id="c-bench-dmg"></div>
      </div>
      <div class="figure">
        <h2>Self-Destructs &amp; Air-Dodges per Minute</h2>
        <p class="caption">Vermilion = avg SDs per 4-stock match; gray = air-dodges/min</p>
        <div class="chart" id="c-bench-sd"></div>
      </div>
    </div>
    <div class="row single">
      <div class="figure">
        <h2>Benchmark Ledger</h2>
        <p class="caption">All recorded multi-match evaluations in state/*_benchmark.json</p>
        <div id="bench-table"></div>
      </div>
    </div>
  </section>

  <section id="view-rl" class="view">
    <div id="rl-host"></div>
  </section>
</div>

<div class="tip" id="tip"></div>

<script>
const DATA = __DATA_JSON__;
document.getElementById("gen-time").textContent = DATA.generated_at;

function setView(id, btn) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav button").forEach(b => b.classList.remove("active"));
  document.getElementById("view-" + id).classList.add("active");
  btn.classList.add("active");
}

const tipEl = document.getElementById("tip");
function showTip(e, text) {
  tipEl.innerHTML = text;
  tipEl.style.display = "block";
  const x = Math.min(window.innerWidth - tipEl.offsetWidth - 12, e.clientX + 14);
  const y = Math.max(8, e.clientY - 12);
  tipEl.style.left = x + "px";
  tipEl.style.top = y + "px";
}
function hideTip() { tipEl.style.display = "none"; }

/* Tufte-style direct-labeled line chart with minimal horizontal hairlines and crosshair hover */
function drawLineChart(elId, seriesList, opts = {}) {
  const el = document.getElementById(elId);
  const series = seriesList.filter(s => s.pts && s.pts.length > 0);
  if (!series.length) {
    el.innerHTML = `<div class="empty">No data recorded yet.</div>`;
    return;
  }

  const W = opts.width || 520, H = opts.height || 228;
  const padL = 42, padR = opts.padR || 112, padT = 10, padB = 28;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  const xs = series.flatMap(s => s.pts.map(p => p.x));
  const ys = series.flatMap(s => s.pts.map(p => p.y));
  let minX = Math.min(...xs), maxX = Math.max(...xs);
  let minY = opts.minY !== undefined ? opts.minY : Math.min(...ys);
  let maxY = opts.maxY !== undefined ? opts.maxY : Math.max(...ys);
  if (minX === maxX) { minX -= 1; maxX += 1; }
  if (minY === maxY) { minY -= 0.05; maxY += 0.05; }
  if (opts.minY === undefined) {
    const pad = (maxY - minY) * 0.08;
    minY = minY >= 0 ? Math.max(0, minY - pad) : minY - pad;
  }
  if (opts.maxY === undefined) maxY = maxY + (maxY - minY) * 0.08;

  const sx = x => padL + ((x - minX) / (maxX - minX)) * plotW;
  const sy = y => padT + plotH - ((y - minY) / (maxY - minY)) * plotH;

  let svg = "";
  const yTicks = 4;
  for (let i = 0; i <= yTicks; i++) {
    const t = i / yTicks;
    const yv = minY + t * (maxY - minY);
    const yp = sy(yv);
    const stroke = i === 0 ? "#4a4842" : "#22211d";
    const sw = i === 0 ? 1 : 0.8;
    svg += `<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${stroke}" stroke-width="${sw}" />`;
    const fmt = opts.pct ? (yv * 100).toFixed(0) + "%" : yv.toFixed(opts.dec ?? 2);
    svg += `<text x="${padL - 7}" y="${(yp + 3.5).toFixed(1)}" text-anchor="end" class="tick">${fmt}</text>`;
  }
  if (minY < 0 && maxY > 0) {
    const y0 = sy(0);
    svg += `<line x1="${padL}" y1="${y0.toFixed(1)}" x2="${W - padR}" y2="${y0.toFixed(1)}" stroke="#4a4842" stroke-width="0.9" stroke-dasharray="3,3" />`;
  }

  const fmtX = v => Math.abs(v) >= 1000000 ? (v / 1000000).toFixed(1) + "M" : (Math.abs(v) >= 10000 ? Math.round(v / 1000) + "k" : String(v));
  const xTickVals = maxX - minX <= 8
    ? Array.from({length: Math.round(maxX - minX) + 1}, (_, i) => Math.round(minX) + i)
    : [0, 0.25, 0.5, 0.75, 1].map(t => Math.round(minX + t * (maxX - minX)));
  xTickVals.forEach(xv => {
    const xp = sx(xv);
    svg += `<text x="${xp.toFixed(1)}" y="${H - 8}" text-anchor="middle" class="tick">${fmtX(xv)}</text>`;
  });

  // Lines + end-of-line direct labels (with simple vertical collision separation)
  const labelSlots = [];
  series.forEach(s => {
    const d = s.pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    const dash = s.dashed ? `stroke-dasharray="4,3"` : "";
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.8}" ${dash} />`;
    const last = s.pts[s.pts.length - 1];
    svg += `<circle cx="${sx(last.x).toFixed(1)}" cy="${sy(last.y).toFixed(1)}" r="2.6" fill="${s.color}" />`;
    labelSlots.push({ y: sy(last.y), rawY: sy(last.y), last, s });
  });

  labelSlots.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labelSlots.length; i++) {
    if (labelSlots[i].y - labelSlots[i - 1].y < 13) {
      labelSlots[i].y = labelSlots[i - 1].y + 13;
    }
  }
  const maxLabelY = H - padB - 2;
  if (labelSlots.length && labelSlots[labelSlots.length - 1].y > maxLabelY) {
    labelSlots[labelSlots.length - 1].y = maxLabelY;
    for (let i = labelSlots.length - 2; i >= 0; i--) {
      if (labelSlots[i + 1].y - labelSlots[i].y < 13) {
        labelSlots[i].y = labelSlots[i + 1].y - 13;
      }
    }
  }
  labelSlots.forEach(item => {
    const valStr = item.s.fmt ? item.s.fmt(item.last.y) : (opts.pct ? (item.last.y * 100).toFixed(1) + "%" : item.last.y.toFixed(opts.dec ?? 3));
    svg += `<text x="${(W - padR + 7).toFixed(1)}" y="${(item.y + 3.5).toFixed(1)}" class="direct-label" fill="${item.s.color}">${item.s.short || item.s.label} ${valStr}</text>`;
  });

  // Invisible hover hit-targets per data point
  series.forEach(s => {
    const stride = s.pts.length > 55 ? Math.ceil(s.pts.length / 45) : 1;
    s.pts.forEach((p, i) => {
      if (i % stride !== 0 && i !== s.pts.length - 1) return;
      const valStr = s.fmt ? s.fmt(p.y) : (opts.pct ? (p.y * 100).toFixed(2) + "%" : p.y.toFixed(4));
      const txt = `${s.label}<br>${opts.xName || "x"} ${p.x} &middot; ${valStr}${p.note ? "<br>" + p.note : ""}`;
      svg += `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="6" fill="transparent" style="cursor:crosshair"
        onmousemove='showTip(event, ${JSON.stringify(txt)})' onmouseleave="hideTip()" />`;
    });
  });

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;
}

/* Horizontal paired bar chart — zero rotated labels, direct numeric end-labels */
function drawHorizBars(elId, rows, pairSpecs) {
  const el = document.getElementById(elId);
  if (!rows.length) {
    el.innerHTML = `<div class="empty">No benchmarks recorded yet.</div>`;
    return;
  }
  const W = 520, rowH = 38, padL = 164, padR = 46, padT = 8, padB = 12;
  const H = padT + padB + rows.length * rowH;
  const maxVal = Math.max(1, ...rows.flatMap(r => pairSpecs.map(p => r[p.key] || 0))) * 1.08;
  const sw = v => ((v || 0) / maxVal) * (W - padL - padR);

  let svg = `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#4a4842" stroke-width="1" />`;
  rows.forEach((r, idx) => {
    const y0 = padT + idx * rowH;
    svg += `<text x="${padL - 10}" y="${(y0 + 18).toFixed(1)}" text-anchor="end" fill="#eae8e3" font-size="11.5" font-weight="500">${r.name}</text>`;
    pairSpecs.forEach((p, pi) => {
      const v = r[p.key] || 0;
      const bw = Math.max(1, sw(v));
      const by = y0 + 5 + pi * 12;
      const tip = `${r.name}<br>${p.label}: ${v.toFixed(p.dec ?? 1)}`;
      svg += `<rect x="${padL}" y="${by}" width="${bw.toFixed(1)}" height="9" fill="${p.color}" style="cursor:pointer"
        onmousemove='showTip(event, ${JSON.stringify(tip)})' onmouseleave="hideTip()" />`;
      svg += `<text x="${(padL + bw + 5).toFixed(1)}" y="${by + 8}" class="tick" fill="${p.color}">${v.toFixed(p.dec ?? 1)}</text>`;
    });
  });

  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${svg}</svg>`;
}

// --- Summary list ---
(function buildSummaryList() {
  let bestLoss = null, bestLossMeta = "";
  let bestF1 = null, bestF1Meta = "";
  DATA.full_runs.forEach(r => {
    r.rows.forEach(x => {
      if (x.val_loss_total != null && (bestLoss === null || x.val_loss_total < bestLoss)) {
        bestLoss = x.val_loss_total; bestLossMeta = `${r.label}, epoch ${x.epoch}`;
      }
      if (x.val_button_macro_f1 != null && (bestF1 === null || x.val_button_macro_f1 > bestF1)) {
        bestF1 = x.val_button_macro_f1; bestF1Meta = `${r.label}, epoch ${x.epoch}`;
      }
    });
  });

  let bestDmg = null, bestDmgMeta = "", bestStocks = null, bestStocksMeta = "";
  DATA.benchmarks.forEach(b => {
    const s = b.summary;
    if (s.damage_dealt != null && (bestDmg === null || s.damage_dealt > bestDmg)) {
      bestDmg = s.damage_dealt; bestDmgMeta = `${b.phase} (${b.mode})`;
    }
    if (s.stocks_taken != null && (bestStocks === null || s.stocks_taken > bestStocks)) {
      bestStocks = s.stocks_taken; bestStocksMeta = `${b.phase} (${b.mode})`;
    }
  });

  const rlLast = DATA.rl.length ? DATA.rl[DATA.rl.length - 1] : null;
  const lgLast = DATA.rl_league && DATA.rl_league.length ? DATA.rl_league[DATA.rl_league.length - 1] : null;
  const items = [
    { lbl: "Lowest validation loss", val: bestLoss != null ? bestLoss.toFixed(4) : "—", ctx: bestLossMeta, cls: "signal" },
    { lbl: "Peak button macro F1", val: bestF1 != null ? (bestF1 * 100).toFixed(1) + "%" : "—", ctx: bestF1Meta },
    { lbl: "Best avg damage vs. CPU", val: bestDmg != null ? bestDmg.toFixed(1) : "—", ctx: bestDmgMeta },
    { lbl: "Best avg stocks vs. CPU", val: bestStocks != null ? bestStocks.toFixed(2) : "—", ctx: bestStocksMeta },
    { lbl: "Curriculum RL (Phase 1)", val: rlLast ? `Upd ${rlLast.update ?? DATA.rl.length}` : "Not started", ctx: rlLast ? `${((rlLast.step || 0)/1e6).toFixed(2)}M frames · Lv.${rlLast.cpu_level ?? "?"} win ${((rlLast.win_rate || 0)*100).toFixed(0)}%` : "awaiting state/rl_metrics.csv" },
  ];
  if (lgLast) {
    const stTag = lgLast.league_stage ? `S${lgLast.league_stage} · ` : "";
    const spW = lgLast.sp_win_rate != null ? `SP ${(lgLast.sp_win_rate*100).toFixed(0)}%` : "";
    const saiW = lgLast.sai_win_rate != null ? `SAI ${(lgLast.sai_win_rate*100).toFixed(0)}%` : "";
    const sbW = lgLast.sb_win_rate != null ? `SB ${(lgLast.sb_win_rate*100).toFixed(0)}%` : "";
    const cpuW = lgLast.cpu_win_rate != null ? `CPU ${(lgLast.cpu_win_rate*100).toFixed(0)}%` : "";
    items.push({
      lbl: "League RL (v3 Staged)",
      val: `Upd ${lgLast.update ?? DATA.rl_league.length}`,
      ctx: `${stTag}${((lgLast.step || 0)/1e6).toFixed(2)}M frames · ${[spW, saiW, sbW, cpuW].filter(Boolean).join(" · ")}`,
    });
  }
  document.getElementById("summary-list").innerHTML = items.map(it =>
    `<li><span class="lbl">${it.lbl}</span><span class="val-wrap"><span class="val ${it.cls || ""}">${it.val}</span><span class="ctx">${it.ctx}</span></span></li>`
  ).join("");
})();

// --- Behavioral Cloning ---
(function buildBC() {
  const shortName = lbl => lbl.replace("Phase ", "P").replace(" · ", " ");

  drawLineChart("c-val-loss", DATA.full_runs.map(r => ({
    label: r.label, short: shortName(r.label), color: r.color, dashed: r.dashed,
    pts: r.rows.filter(x => x.val_loss_total != null).map(x => ({
      x: x.epoch, y: x.val_loss_total, note: `train ${(x.train_loss_total ?? 0).toFixed(4)} · lr ${(x.lr ?? 0).toExponential(1)}`
    })),
  })), { xName: "epoch", dec: 3 });

  drawLineChart("c-btn-f1", DATA.full_runs.map(r => ({
    label: r.label, short: shortName(r.label), color: r.color, dashed: r.dashed,
    pts: r.rows.filter(x => x.val_button_macro_f1 != null).map(x => ({ x: x.epoch, y: x.val_button_macro_f1 })),
  })), { xName: "epoch", pct: true, minY: 0.45, maxY: 0.95 });

  drawLineChart("c-stick-nn", DATA.full_runs.map(r => ({
    label: r.label, short: shortName(r.label), color: r.color, dashed: r.dashed,
    pts: r.rows.filter(x => x.val_main_acc_non_neutral != null).map(x => ({ x: x.epoch, y: x.val_main_acc_non_neutral })),
  })), { xName: "epoch", pct: true, minY: 0.50, maxY: 0.90 });

  const inc = DATA.incremental;
  drawLineChart("c-inc-loss", [
    { label: "Val Loss", short: "Val", color: "#eae8e3", pts: inc.filter(r => r.val_loss_total != null).map(r => ({ x: r.batch_id, y: r.val_loss_total })) },
    { label: "Train Loss", short: "Train", color: "#73716a", dashed: true, pts: inc.filter(r => r.train_loss_total != null).map(r => ({ x: r.batch_id, y: r.train_loss_total })) },
  ], { xName: "batch", dec: 2 });
})();

// --- Benchmarks ---
(function buildBench() {
  const rows = DATA.benchmarks.map(b => ({
    name: `${b.phase.replace("Phase ", "P")} · ${b.mode.replace("v2_", "").replace("carried_hidden", "carried").replace("sliding_window_64", "win64")}`,
    dmg_d: b.summary.damage_dealt || 0,
    dmg_t: b.summary.damage_taken || 0,
    sd: b.summary.self_destructs || 0,
    ad: b.summary.air_dodges_per_min || 0,
  }));

  drawHorizBars("c-bench-dmg", rows, [
    { key: "dmg_d", label: "Damage Dealt", color: "#4ea87f", dec: 1 },
    { key: "dmg_t", label: "Damage Taken", color: "#6e6c65", dec: 1 },
  ]);

  drawHorizBars("c-bench-sd", rows, [
    { key: "sd", label: "Self-Destructs", color: "#e05a3a", dec: 2 },
    { key: "ad", label: "Air-Dodges/min", color: "#6e6c65", dec: 2 },
  ]);

  const tbl = document.getElementById("bench-table");
  if (!DATA.benchmarks.length) {
    tbl.innerHTML = `<div class="empty">No benchmark files found in state/.</div>`;
    return;
  }
  const bestD = Math.max(...DATA.benchmarks.map(b => b.summary.damage_dealt || 0));
  tbl.innerHTML = `<table>
    <thead><tr>
      <th>Phase</th><th>Mode</th><th>N</th><th>Stocks</th><th>Win</th>
      <th>Dmg Dealt</th><th>Dmg Taken</th><th>Ratio</th><th>SDs</th><th>AD/min</th><th>Speed</th>
    </tr></thead>
    <tbody>${DATA.benchmarks.map(b => {
      const s = b.summary;
      const ratio = s.damage_taken > 0 ? (s.damage_dealt / s.damage_taken).toFixed(2) + "x" : "—";
      const isBest = s.damage_dealt === bestD && bestD > 0;
      return `<tr>
        <td>${b.phase}</td>
        <td>${b.mode}</td>
        <td>${s.num_matches ?? "—"}</td>
        <td>${(s.stocks_taken ?? 0).toFixed(2)}–${(s.stocks_lost ?? 0).toFixed(2)}</td>
        <td>${((s.win_rate ?? 0) * 100).toFixed(0)}%</td>
        <td class="${isBest ? "num-good" : ""}">${(s.damage_dealt ?? 0).toFixed(1)}</td>
        <td>${(s.damage_taken ?? 0).toFixed(1)}</td>
        <td>${ratio}</td>
        <td class="${(s.self_destructs ?? 0) >= 2.5 ? "num-signal" : ""}">${(s.self_destructs ?? 0).toFixed(2)}</td>
        <td>${(s.air_dodges_per_min ?? 0).toFixed(2)}</td>
        <td>${(s.avg_speed_x ?? 0).toFixed(1)}x</td>
      </tr>`;
    }).join("")}</tbody>
  </table>`;
})();

// --- RL ---
(function buildRL() {
  const rl = DATA.rl || [];
  const lg = DATA.rl_league || [];
  const host = document.getElementById("rl-host");
  if (!rl.length && !lg.length) {
    host.innerHTML = `<div class="figure">
      <h2>Reinforcement Learning Telemetry</h2>
      <div class="empty">
        No <code>state/rl_metrics.csv</code> exists yet. Once PPO/RL training logs rows, re-run <code>python visualize.py</code>.
      </div>
    </div>`;
    return;
  }

  const smoothPts = (pts, win = 10) => {
    if (!pts.length) return [];
    const out = [];
    let acc = 0;
    for (let i = 0; i < pts.length; i++) {
      acc += pts[i].y;
      if (i >= win) acc -= pts[i - win].y;
      const denom = Math.min(i + 1, win);
      out.push({ x: pts[i].x, y: acc / denom, note: `raw ${pts[i].y.toFixed(2)}` });
    }
    return out;
  };
  const recentAvg = (rows, k, win = 10) => {
    const vals = rows.map(r => r[k]).filter(v => v != null && v !== "");
    if (!vals.length) return null;
    const slice = vals.slice(-win);
    return slice.reduce((a, b) => a + b, 0) / slice.length;
  };

  let html = "";
  if (lg.length) {
    const fmtWin = k => {
      const v = recentAvg(lg, k, 10);
      return v == null ? "—" : (v * 100).toFixed(0) + "%";
    };
    html += `
    <div style="margin-bottom:28px;">
      <div class="row">
        <div class="figure">
          <h2>Self-Play Pool</h2>
          <p class="caption">10-update rolling avg (20 matches) · recent win rate ${fmtWin("sp_win_rate")}</p>
          <div class="chart" id="c-lg-sp"></div>
        </div>
        <div class="figure">
          <h2>Slippi-AI (ONNX)</h2>
          <p class="caption">10-update rolling avg (Ganon, Fox, Marth, Falco) · recent win rate ${fmtWin("sai_win_rate")}</p>
          <div class="chart" id="c-lg-sai"></div>
        </div>
      </div>
      <div class="row">
        <div class="figure">
          <h2>SmashBot Fox</h2>
          <p class="caption">10-update rolling avg (staged diff 2→3→4) · recent win rate ${fmtWin("sb_win_rate")}</p>
          <div class="chart" id="c-lg-sb"></div>
        </div>
        <div class="figure">
          <h2>Rotated CPUs</h2>
          <p class="caption">10-update rolling avg (Lv.7→9 Marth, Fox, Falco, Falcon, Peach) · recent win rate ${fmtWin("cpu_win_rate")}</p>
          <div class="chart" id="c-lg-cpu"></div>
        </div>
      </div>
      <div class="row">
        <div class="figure">
          <h2>League Mean Return &amp; Air-Dodges</h2>
          <p class="caption">Mean reward alongside total AD/min (includes wavedashes) vs. offstage panic AD/min</p>
          <div class="chart" id="c-lg-ret"></div>
        </div>
        <div class="figure">
          <h2>League PPO &amp; BC Anchor Stability</h2>
          <p class="caption">BC KL divergence, entropy, value loss, and policy loss</p>
          <div class="chart" id="c-lg-ppo"></div>
        </div>
      </div>
    </div>`;
  }
  if (rl.length) {
    html += `
    <div style="${lg.length ? "padding-top:24px;border-top:1px solid var(--rule);" : ""}">
      <div class="row">
        <div class="figure">
          <h2>Phase 1 Curriculum · Mean Return &amp; Win Rate</h2>
          <p class="caption">Lv.3 → Lv.5 → Lv.7 CPU curriculum (10.09M frames, 100 updates)</p>
          <div class="chart" id="c-rl-ret"></div>
        </div>
        <div class="figure">
          <h2>Phase 1 Curriculum · Stocks &amp; Self-Destructs</h2>
          <p class="caption">Tracks offstage recovery improvement and stock conversion</p>
          <div class="chart" id="c-rl-stocks"></div>
        </div>
      </div>
      <div class="row">
        <div class="figure">
          <h2>Phase 1 Curriculum · Damage Dealt vs. Taken</h2>
          <p class="caption">Neutral exchange efficiency per match</p>
          <div class="chart" id="c-rl-dmg"></div>
        </div>
        <div class="figure">
          <h2>Phase 1 Curriculum · PPO Diagnostics</h2>
          <p class="caption">Policy loss, value loss, entropy, and KL divergence</p>
          <div class="chart" id="c-rl-ppo"></div>
        </div>
      </div>
    </div>`;
  }
  host.innerHTML = html;

  const mkFrom = (rows, xKey, k, label, short, color, dashed = false) => ({
    label, short, color, dashed,
    pts: rows.filter(r => r[k] != null && r[k] !== "").map((r, i) => ({ x: r[xKey] ?? i, y: r[k] })),
  });

  const mkSmooth = (rows, xKey, k, label, short, color, dashed = false, win = 10, scale = 1, fmt = null) => ({
    label, short, color, dashed, fmt,
    pts: smoothPts(rows.filter(r => r[k] != null && r[k] !== "").map((r, i) => ({ x: r[xKey] ?? i, y: r[k] * scale })), win),
  });

  if (lg.length) {
    const lx = lg[0].step != null ? "step" : "update";
    const oppOpts = { xName: lx, minY: 0, maxY: 4.0, dec: 2, height: 195, padR: 98 };
    const winFmt = y => ((y / 4.0) * 100).toFixed(0) + "%";

    drawLineChart("c-lg-sp", [
      mkSmooth(lg, lx, "sp_stocks_taken", "Stocks Taken (10-upd avg)", "Taken", "#eae8e3", false, 10),
      mkSmooth(lg, lx, "sp_win_rate", "Win Rate (10-upd avg, 100%=4.0)", "Win", "#4ea87f", false, 10, 4.0, winFmt),
      mkSmooth(lg, lx, "sp_sd", "Self-Destructs (10-upd avg)", "SDs", "#e05a3a", true, 10),
    ], oppOpts);

    drawLineChart("c-lg-sai", [
      mkSmooth(lg, lx, "sai_stocks_taken", "Stocks Taken (10-upd avg)", "Taken", "#5da5e8", false, 10),
      mkSmooth(lg, lx, "sai_win_rate", "Win Rate (10-upd avg, 100%=4.0)", "Win", "#4ea87f", false, 10, 4.0, winFmt),
      mkSmooth(lg, lx, "sai_sd", "Self-Destructs (10-upd avg)", "SDs", "#e05a3a", true, 10),
    ], oppOpts);

    drawLineChart("c-lg-sb", [
      mkSmooth(lg, lx, "sb_stocks_taken", "Stocks Taken (10-upd avg)", "Taken", "#d49448", false, 10),
      mkSmooth(lg, lx, "sb_win_rate", "Win Rate (10-upd avg, 100%=4.0)", "Win", "#4ea87f", false, 10, 4.0, winFmt),
      mkSmooth(lg, lx, "sb_sd", "Self-Destructs (10-upd avg)", "SDs", "#e05a3a", true, 10),
    ], oppOpts);

    drawLineChart("c-lg-cpu", [
      mkSmooth(lg, lx, "cpu_stocks_taken", "Stocks Taken (10-upd avg)", "Taken", "#b496e8", false, 10),
      mkSmooth(lg, lx, "cpu_win_rate", "Win Rate (10-upd avg, 100%=4.0)", "Win", "#4ea87f", false, 10, 4.0, winFmt),
      mkSmooth(lg, lx, "cpu_sd", "Self-Destructs (10-upd avg)", "SDs", "#e05a3a", true, 10),
    ], oppOpts);

    drawLineChart("c-lg-ret", [
      mkSmooth(lg, lx, "reward", "Mean Reward (5-upd avg)", "Reward", "#e05a3a", false, 5),
      mkFrom(lg, lx, "air_dodges_per_min", "Total AD/min (w/ wavedash)", "AD/m", "#73716a", true),
      mkFrom(lg, lx, "offstage_ad_per_min", "Offstage Panic AD/min", "Off AD/m", "#d49448", true),
    ], { xName: lx, dec: 2 });

    drawLineChart("c-lg-ppo", [
      mkFrom(lg, lx, "bc_kl", "BC KL Anchor", "BC KL", "#e05a3a"),
      mkFrom(lg, lx, "entropy", "Entropy", "Ent", "#4ea87f", true),
      mkFrom(lg, lx, "value_loss", "Value Loss", "Value", "#73716a"),
      mkFrom(lg, lx, "policy_loss", "Policy Loss", "Policy", "#eae8e3", true),
    ], { xName: lx, dec: 3 });
  }

  if (rl.length) {
    const xKey = rl[0].step != null ? "step" : (rl[0].episode != null ? "episode" : "update");
    const mk = (k, label, short, color, dashed = false) => mkFrom(rl, xKey, k, label, short, color, dashed);

    drawLineChart("c-rl-ret", [
      mk("reward", "Mean Reward", "Reward", "#e05a3a"),
      mk("mean_return", "Mean Return", "Return", "#e05a3a"),
      mk("win_rate", "Win Rate", "Win%", "#4ea87f", true),
    ], { xName: xKey, dec: 2 });

    drawLineChart("c-rl-stocks", [
      mk("stocks_taken", "Stocks Taken", "Taken", "#4ea87f"),
      mk("stocks_lost", "Stocks Lost", "Lost", "#73716a"),
      mk("self_destructs", "Self-Destructs", "SDs", "#e05a3a", true),
    ], { xName: xKey, minY: 0, maxY: 4.2, dec: 2 });

    drawLineChart("c-rl-dmg", [
      mk("damage_dealt", "Damage Dealt", "Dealt", "#4ea87f"),
      mk("damage_taken", "Damage Taken", "Taken", "#73716a", true),
    ], { xName: xKey, minY: 0, dec: 1 });

    drawLineChart("c-rl-ppo", [
      mk("policy_loss", "Policy Loss", "Policy", "#eae8e3"),
      mk("value_loss", "Value Loss", "Value", "#73716a"),
      mk("entropy", "Entropy", "Ent", "#4ea87f", true),
      mk("kl_div", "KL Div", "KL", "#e05a3a", true),
    ], { xName: xKey, dec: 3 });
  }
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
    parser = argparse.ArgumentParser(description="Build Tufte-inspired HTML report for Melee BC & RL metrics.")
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
