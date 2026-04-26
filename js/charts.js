// ── Canvas Chart Engine ──────────────────────────────────────────────────────
// Lightweight charting without external dependencies

const CHART_COLORS = {
  green: '#0b8a3e',
  red: '#c0392b',
  greenFill: 'rgba(11,138,62,0.12)',
  redFill: 'rgba(192,57,43,0.08)',
  accent: '#0b6e4f',
  accentFill: 'rgba(11,110,79,0.1)',
  blue: '#1a56c4',
  orange: '#d97706',
  gray: '#cccccc',
  gridLine: '#f0f0f0',
  text: '#999999',
  darkText: '#333333',
};

function getCanvasCtx(id) {
  const el = document.getElementById(id);
  if (!el) return null;
  const dpr = window.devicePixelRatio || 1;
  const rect = el.getBoundingClientRect();
  el.width = rect.width * dpr || el.width;
  el.height = el.offsetHeight * dpr || el.height;
  const ctx = el.getContext('2d');
  ctx.scale(dpr, dpr);
  el._logicalWidth = rect.width || el.width / dpr;
  el._logicalHeight = el.offsetHeight || el.height / dpr;
  return ctx;
}

// ── LINE / AREA CHART ────────────────────────────────────────────────────────
function drawLineChart(canvasId, datasets, labels, opts = {}) {
  const ctx = getCanvasCtx(canvasId);
  if (!ctx) return;
  const W = ctx.canvas._logicalWidth;
  const H = ctx.canvas._logicalHeight;
  const PAD = { top: 20, right: 20, bottom: 32, left: 58 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;

  ctx.clearRect(0, 0, W, H);

  // Compute range
  let allVals = datasets.flatMap(d => d.data);
  let minV = opts.minV !== undefined ? opts.minV : Math.min(...allVals);
  let maxV = opts.maxV !== undefined ? opts.maxV : Math.max(...allVals);
  const pad = (maxV - minV) * 0.08;
  minV -= pad; maxV += pad;

  const xScale = i => PAD.left + (i / (labels.length - 1)) * plotW;
  const yScale = v => PAD.top + (1 - (v - minV) / (maxV - minV)) * plotH;

  // Grid
  ctx.strokeStyle = CHART_COLORS.gridLine;
  ctx.lineWidth = 1;
  const gridCount = 5;
  for (let i = 0; i <= gridCount; i++) {
    const y = PAD.top + (i / gridCount) * plotH;
    ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(PAD.left + plotW, y); ctx.stroke();
    const val = maxV - (i / gridCount) * (maxV - minV);
    ctx.fillStyle = CHART_COLORS.text;
    ctx.font = '10px sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText((opts.prefix || '') + formatNum(val, opts.decimals || 2), PAD.left - 4, y + 4);
  }

  // X labels
  const step = Math.ceil(labels.length / 6);
  ctx.fillStyle = CHART_COLORS.text;
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'center';
  labels.forEach((l, i) => {
    if (i % step === 0 || i === labels.length - 1) {
      ctx.fillText(l, xScale(i), H - 6);
    }
  });

  // Datasets
  datasets.forEach(ds => {
    if (!ds.data.length) return;

    // Fill
    if (ds.fill) {
      ctx.beginPath();
      ctx.moveTo(xScale(0), yScale(ds.data[0]));
      ds.data.forEach((v, i) => ctx.lineTo(xScale(i), yScale(v)));
      ctx.lineTo(xScale(ds.data.length - 1), PAD.top + plotH);
      ctx.lineTo(xScale(0), PAD.top + plotH);
      ctx.closePath();
      ctx.fillStyle = ds.fillColor || CHART_COLORS.accentFill;
      ctx.fill();
    }

    // Line
    ctx.beginPath();
    ctx.strokeStyle = ds.color || CHART_COLORS.accent;
    ctx.lineWidth = ds.lineWidth || 1.8;
    if (ds.dashed) ctx.setLineDash([4, 3]); else ctx.setLineDash([]);
    ctx.lineJoin = 'round';
    ds.data.forEach((v, i) => {
      if (i === 0) ctx.moveTo(xScale(i), yScale(v)); else ctx.lineTo(xScale(i), yScale(v));
    });
    ctx.stroke();
    ctx.setLineDash([]);
  });

  // Zero line
  if (opts.zeroLine && minV < 0 && maxV > 0) {
    ctx.strokeStyle = '#ccc';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(PAD.left, yScale(0));
    ctx.lineTo(PAD.left + plotW, yScale(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Legend
  if (opts.legend && datasets.length > 1) {
    let lx = PAD.left;
    datasets.forEach(ds => {
      ctx.fillStyle = ds.color;
      ctx.fillRect(lx, 6, 20, 3);
      ctx.fillStyle = CHART_COLORS.text;
      ctx.font = '10px sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(ds.label || '', lx + 24, 12);
      lx += ctx.measureText(ds.label || '').width + 40;
    });
  }
}

// ── BAR CHART ────────────────────────────────────────────────────────────────
function drawBarChart(canvasId, data, labels, opts = {}) {
  const ctx = getCanvasCtx(canvasId);
  if (!ctx) return;
  const W = ctx.canvas._logicalWidth;
  const H = ctx.canvas._logicalHeight;
  const PAD = { top: 20, right: 20, bottom: 32, left: 58 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;

  ctx.clearRect(0, 0, W, H);

  const minV = Math.min(0, ...data);
  const maxV = Math.max(0, ...data);
  const range = maxV - minV || 1;
  const barW = Math.max(2, (plotW / data.length) * 0.7);
  const gap = plotW / data.length;

  const yScale = v => PAD.top + (1 - (v - minV) / range) * plotH;
  const y0 = yScale(0);

  // Grid
  ctx.strokeStyle = CHART_COLORS.gridLine;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = PAD.top + (i / 4) * plotH;
    ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(PAD.left + plotW, y); ctx.stroke();
    const val = maxV - (i / 4) * range;
    ctx.fillStyle = CHART_COLORS.text;
    ctx.font = '10px sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(formatNum(val, 3), PAD.left - 4, y + 4);
  }

  // Bars
  data.forEach((v, i) => {
    const x = PAD.left + i * gap + (gap - barW) / 2;
    const color = v >= 0 ? CHART_COLORS.green : CHART_COLORS.red;
    ctx.fillStyle = color + 'cc';
    const barH = Math.abs(yScale(v) - y0);
    ctx.fillRect(x, v >= 0 ? yScale(v) : y0, barW, barH);
  });

  // X labels
  const step = Math.ceil(labels.length / 6);
  ctx.fillStyle = CHART_COLORS.text;
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'center';
  labels.forEach((l, i) => {
    if (i % step === 0 || i === labels.length - 1) {
      ctx.fillText(l, PAD.left + i * gap + gap / 2, H - 6);
    }
  });
}

// ── PIE CHART ────────────────────────────────────────────────────────────────
function drawPieChart(canvasId, segments) {
  const ctx = getCanvasCtx(canvasId);
  if (!ctx) return;
  const W = ctx.canvas._logicalWidth;
  const H = ctx.canvas._logicalHeight;
  const cx = W / 2, cy = H / 2;
  const r = Math.min(W, H) * 0.38;
  const innerR = r * 0.5;

  ctx.clearRect(0, 0, W, H);

  const total = segments.reduce((s, sg) => s + sg.value, 0);
  let angle = -Math.PI / 2;

  segments.forEach(sg => {
    const slice = (sg.value / total) * 2 * Math.PI;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, angle, angle + slice);
    ctx.closePath();
    ctx.fillStyle = sg.color;
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Label
    const midAngle = angle + slice / 2;
    const lx = cx + (r * 0.72) * Math.cos(midAngle);
    const ly = cy + (r * 0.72) * Math.sin(midAngle);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 11px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(`${((sg.value / total) * 100).toFixed(0)}%`, lx, ly + 4);

    angle += slice;
  });

  // Inner hole
  ctx.beginPath();
  ctx.arc(cx, cy, innerR, 0, 2 * Math.PI);
  ctx.fillStyle = '#fff';
  ctx.fill();

  // Center text
  ctx.fillStyle = '#333';
  ctx.font = 'bold 12px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('SHAP', cx, cy - 4);
  ctx.font = '10px sans-serif';
  ctx.fillStyle = '#999';
  ctx.fillText('Groups', cx, cy + 12);
}

// ── CANDLESTICK CHART ─────────────────────────────────────────────────────────
function drawCandlestickChart(canvasId, ohlcData, opts = {}) {
  const ctx = getCanvasCtx(canvasId);
  if (!ctx) return;
  const W = ctx.canvas._logicalWidth;
  const H = ctx.canvas._logicalHeight;
  const PAD = { top: 20, right: 20, bottom: 32, left: 68 };
  const plotW = W - PAD.left - PAD.right;
  const plotH = H - PAD.top - PAD.bottom;

  ctx.clearRect(0, 0, W, H);

  const allH = ohlcData.map(d => d.high), allL = ohlcData.map(d => d.low);
  let minV = Math.min(...allL), maxV = Math.max(...allH);
  const pad = (maxV - minV) * 0.06;
  minV -= pad; maxV += pad;

  const yScale = v => PAD.top + (1 - (v - minV) / (maxV - minV)) * plotH;
  const candleW = Math.max(2, (plotW / ohlcData.length) * 0.65);
  const gap = plotW / ohlcData.length;
  const sym = opts.currency || '$';

  // Grid
  ctx.strokeStyle = CHART_COLORS.gridLine;
  ctx.lineWidth = 1;
  for (let i = 0; i <= 5; i++) {
    const y = PAD.top + (i / 5) * plotH;
    ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(PAD.left + plotW, y); ctx.stroke();
    const val = maxV - (i / 5) * (maxV - minV);
    ctx.fillStyle = CHART_COLORS.text;
    ctx.font = '10px sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(sym + formatNum(val, val > 100 ? 0 : 2), PAD.left - 4, y + 4);
  }

  // Candles
  ohlcData.forEach((d, i) => {
    const x = PAD.left + i * gap + gap / 2;
    const isUp = d.close >= d.open;
    const col = isUp ? CHART_COLORS.green : CHART_COLORS.red;

    // Wick
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, yScale(d.high));
    ctx.lineTo(x, yScale(d.low));
    ctx.stroke();

    // Body
    const bodyTop = yScale(Math.max(d.open, d.close));
    const bodyBot = yScale(Math.min(d.open, d.close));
    const bodyH = Math.max(1, bodyBot - bodyTop);
    ctx.fillStyle = col;
    ctx.fillRect(x - candleW / 2, bodyTop, candleW, bodyH);
  });

  // X labels
  const step = Math.ceil(ohlcData.length / 6);
  ctx.fillStyle = CHART_COLORS.text;
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'center';
  ohlcData.forEach((d, i) => {
    if (i % step === 0 || i === ohlcData.length - 1) {
      ctx.fillText(d.date.slice(5), PAD.left + i * gap + gap / 2, H - 6);
    }
  });
}

// ── HORIZONTAL BAR (for predict) ─────────────────────────────────────────────
function drawHorizontalBars(canvasId, items) {
  const ctx = getCanvasCtx(canvasId);
  if (!ctx) return;
  const W = ctx.canvas._logicalWidth;
  const H = ctx.canvas._logicalHeight;
  ctx.clearRect(0, 0, W, H);

  const barH = 26;
  const PAD_LEFT = 90;
  const PAD_RIGHT = 80;
  const barMaxW = W - PAD_LEFT - PAD_RIGHT;

  const maxVal = Math.max(...items.map(it => Math.abs(it.change)));

  items.forEach((it, i) => {
    const y = 10 + i * (barH + 10);
    const bw = (Math.abs(it.change) / (maxVal || 1)) * barMaxW * 0.8;
    const col = it.change >= 0 ? CHART_COLORS.green : CHART_COLORS.red;

    // Ticker label
    ctx.fillStyle = '#333';
    ctx.font = 'bold 12px sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(it.ticker, PAD_LEFT - 8, y + barH / 2 + 4);

    // Bar
    ctx.fillStyle = col + '33';
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(PAD_LEFT, y, bw, barH, 3);
    ctx.fill();
    ctx.stroke();

    // Change label
    ctx.fillStyle = col;
    ctx.font = 'bold 12px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText((it.change >= 0 ? '+' : '') + it.change.toFixed(2) + '%', PAD_LEFT + bw + 8, y + barH / 2 + 4);
  });
}

// ── UTILS ────────────────────────────────────────────────────────────────────
function formatNum(v, dec = 2) {
  if (Math.abs(v) >= 1e9) return (v / 1e9).toFixed(1) + 'B';
  if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (Math.abs(v) >= 1e3) return (v / 1e3).toFixed(1) + 'K';
  return v.toFixed(dec);
}
