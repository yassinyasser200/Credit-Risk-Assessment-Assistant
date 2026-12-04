// Small dependency-free SVG charts for the Insights view.
// Thin bars with 4px rounded data-ends anchored to the baseline, recessive grid, hover tooltips,
// and a table view for every chart.
import { escapeHtml } from './graph3d.js';

let tip;
function tooltip() {
  if (!tip) {
    tip = document.createElement('div');
    tip.className = 'tooltip';
    document.body.appendChild(tip);
  }
  return tip;
}
function bindTip(svg) {
  const t = tooltip();
  svg.addEventListener('pointermove', (e) => {
    const target = e.target.closest('[data-tip]');
    if (!target) { t.classList.remove('on'); return; }
    t.innerHTML = target.getAttribute('data-tip');
    t.style.left = `${e.clientX + 14}px`;
    t.style.top = `${e.clientY + 12}px`;
    t.classList.add('on');
  });
  svg.addEventListener('pointerleave', () => t.classList.remove('on'));
}

const pct = (v) => `${(v * 100).toFixed(1)}%`;

// Horizontal bars, one series. rows: [{group, default_rate, count}]
export function hbar(el, rows, { color = '#8b5cf6', max = null, format = pct, valueKey = 'default_rate', note = '' } = {}) {
  const W = 520, rowH = 30, left = 150, right = 64, top = 10;
  const H = top + rows.length * rowH + 22;
  const vmax = max ?? Math.max(...rows.map((r) => r[valueKey]), 0.0001);
  const x = (v) => left + (v / vmax) * (W - left - right);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * vmax);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(note)}">`;
  s += '<g class="grid">' + ticks.map((t) => `<line x1="${x(t)}" x2="${x(t)}" y1="${top - 4}" y2="${H - 20}"/>`).join('') + '</g>';
  s += '<g class="axis">' + ticks.map((t) => `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${format(t)}</text>`).join('') + '</g>';
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    const w = Math.max(x(r[valueKey]) - left, 2);
    const tipText = `<b>${escapeHtml(r.group)}</b><br>${format(r[valueKey])}${r.count != null ? ` · ${r.count.toLocaleString()} loans` : ''}`;
    s += `<text x="${left - 10}" y="${y + rowH / 2 + 4}" text-anchor="end">${escapeHtml(r.group)}</text>`;
    s += `<path class="bar" fill="${color}" d="${roundedBar(left, y + 7, w, rowH - 14)}" data-tip="${escapeHtml(tipText)}"/>`;
    s += `<rect class="hit" x="${left}" y="${y}" width="${W - left - right}" height="${rowH}" fill="transparent" data-tip="${escapeHtml(tipText)}"/>`;
    s += `<text x="${left + w + 6}" y="${y + rowH / 2 + 4}" style="fill:var(--text)">${format(r[valueKey])}</text>`;
  });
  s += '</svg>';
  el.innerHTML = s;
  bindTip(el.querySelector('svg'));
}

// Grouped horizontal bars, two series. rows: [{metric, a, b}]
export function groupedHbar(el, rows, series) {
  const W = 780, rowH = 44, left = 150, right = 56, top = 6;
  const H = top + rows.length * rowH + 22;
  const x = (v) => left + v * (W - left - right);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Model metrics comparison">`;
  s += '<g class="grid">' + [0, 0.25, 0.5, 0.75, 1].map((t) => `<line x1="${x(t)}" x2="${x(t)}" y1="0" y2="${H - 20}"/>`).join('') + '</g>';
  s += '<g class="axis">' + [0, 0.25, 0.5, 0.75, 1].map((t) => `<text x="${x(t)}" y="${H - 6}" text-anchor="middle">${t.toFixed(2)}</text>`).join('') + '</g>';
  rows.forEach((r, i) => {
    const y = top + i * rowH;
    s += `<text x="${left - 10}" y="${y + rowH / 2 + 2}" text-anchor="end">${escapeHtml(r.metric)}</text>`;
    series.forEach((ser, j) => {
      const v = r[ser.key];
      const by = y + 6 + j * 16;   // 2px surface gap between the paired bars
      const tipText = `<b>${escapeHtml(r.metric)}</b><br>${escapeHtml(ser.name)}: ${v.toFixed(3)}`;
      s += `<path class="bar" fill="${ser.color}" d="${roundedBar(left, by, x(v) - left, 14)}" data-tip="${escapeHtml(tipText)}"/>`;
      s += `<text x="${x(v) + 6}" y="${by + 11}" style="fill:var(--text)">${v.toFixed(3)}</text>`;
    });
  });
  s += '</svg>';
  el.innerHTML = s;
  bindTip(el.querySelector('svg'));
}

// Rect with a 4px radius on the data end only (anchored flat at the baseline).
function roundedBar(x, y, w, h) {
  const r = Math.min(4, w / 2, h / 2);
  return `M${x},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h} H${x} Z`;
}

export function tableView(rows, cols) {
  return `<details class="tableview"><summary>Table view</summary><div class="table-wrap"><table class="table"><thead><tr>${
    cols.map((c) => `<th>${escapeHtml(c.label)}</th>`).join('')}</tr></thead><tbody>${
    rows.map((r) => `<tr>${cols.map((c) => `<td>${escapeHtml(c.fmt ? c.fmt(r[c.key]) : r[c.key])}</td>`).join('')}</tr>`).join('')
  }</tbody></table></div></details>`;
}
