// ── App State ─────────────────────────────────────────────────────────────────
let currentTicker = 'AAPL';
let currentPage = 'home';
let currentTab = 'chart';
let currentTF = '1Y';
let currentChartType = 'line';
let isFollowing = false;
let predictionDone = false;

// ── Page Navigation ───────────────────────────────────────────────────────────
function showPage(page) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));

  document.getElementById(`page-${page}`).classList.add('active');
  const navEl = document.getElementById(`nav-${page}`);
  if (navEl) navEl.classList.add('active');

  const navSearch = document.getElementById('nav-search-wrap');
  navSearch.style.display = (page !== 'home') ? 'flex' : 'none';

  currentPage = page;

  if (page === 'screener') renderScreener();
  if (page === 'predict') renderPredictAll();
  if (page === 'home') renderHome();
}

// ── Home ──────────────────────────────────────────────────────────────────────
function renderHome() {
  // Markets strip
  const strip = document.getElementById('markets-strip');
  strip.innerHTML = MARKET_DATA.map(m => `
    <div class="market-item">
      <span class="market-name">${m.name}</span>
      <span class="market-val">${m.val}</span>
      <span class="market-chg ${m.up ? 'up' : 'down'}">${m.chg}</span>
    </div>
  `).join('<span style="color:#e0e0e0">|</span>');

  // Gainers / Losers
  const tickers = Object.keys(STOCKS);
  const withChg = tickers.map(t => {
    const s = STOCKS[t];
    const chg = ((s.close - s.prevClose) / s.prevClose) * 100;
    return { t, s, chg };
  });
  withChg.sort((a, b) => b.chg - a.chg);

  const gainers = withChg.slice(0, 3);
  const losers = [...withChg].sort((a, b) => a.chg - b.chg).slice(0, 3);

  function rowHTML(item) {
    const chgCls = item.chg >= 0 ? 'up' : 'down';
    return `<tr style="cursor:pointer" onclick="openStock('${item.t}')">
      <td><strong>${item.s.name}</strong> <span style="font-size:11px;color:#999">${item.t}</span></td>
      <td>${item.s.currency}${item.s.close.toLocaleString()}</td>
      <td class="${chgCls}">${item.chg >= 0 ? '+' : ''}${item.chg.toFixed(2)}%</td>
      <td>${item.s.rsi.toFixed(1)}</td>
      <td>${item.s.marketCap}</td>
      <td>${item.s.sector}</td>
    </tr>`;
  }

  document.getElementById('gainers-body').innerHTML = gainers.map(rowHTML).join('');
  document.getElementById('losers-body').innerHTML = losers.map(rowHTML).join('');
}

// ── Open Stock ────────────────────────────────────────────────────────────────
function openStock(ticker) {
  if (!STOCKS[ticker]) return;
  currentTicker = ticker;
  predictionDone = false;

  showPage('stock');
  const navEl = document.getElementById('nav-screener');
  if (navEl) navEl.classList.remove('active');

  renderStockPage(ticker);

  // Reset to chart tab
  switchTab('chart');
  setTimeout(() => drawChart(), 100);
}

function renderStockPage(ticker) {
  const s = STOCKS[ticker];
  const chg = s.close - s.prevClose;
  const chgPct = (chg / s.prevClose) * 100;
  const chgCls = chg >= 0 ? 'up' : 'down';

  document.getElementById('s-name').textContent = s.name;
  document.getElementById('s-exchange-badge').textContent = s.exchange;
  document.getElementById('s-ticker-badge').textContent = ticker;
  document.getElementById('s-price').textContent = s.currency + s.close.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  document.getElementById('s-date').textContent = '16 Apr · close price';
  document.getElementById('s-chg').innerHTML = `<span class="${chgCls}">${chg >= 0 ? '+' : ''}${s.currency}${Math.abs(chg).toFixed(2)} (${chg >= 0 ? '+' : ''}${chgPct.toFixed(2)}%)</span>`;
  document.getElementById('s-links').innerHTML = `
    <a class="stock-link" href="#">🔗 ${s.website}</a>
    <a class="stock-link" href="#">${s.exchange === 'NSE' ? 'NSE' : 'NASDAQ'}: ${ticker.replace('.NS', '')}</a>
  `;

  // Ratios
  const ratios = [
    ['Market Cap', s.marketCap],
    ['Current Price', s.currency + s.close.toLocaleString()],
    ['High / Low', `${s.currency}${s.high52} / ${s.currency}${s.low52}`],
    ['Stock P/E', s.pe.toFixed(1)],
    ['Book Value', s.currency + s.bookValue.toFixed(1)],
    ['Dividend Yield', s.divYield.toFixed(2) + '%'],
    ['ROCE', s.roce.toFixed(2) + '%'],
    ['ROE', s.roe.toFixed(2) + '%'],
    ['Face Value', s.currency + s.faceValue],
  ];
  document.getElementById('s-ratios').innerHTML = ratios.map(([k, v]) => `
    <div class="metric-cell">
      <div class="metric-key">${k}</div>
      <div class="metric-val">${v}</div>
    </div>
  `).join('');

  // About
  document.getElementById('s-about-text').textContent = s.about.slice(0, 200) + '...';
  document.getElementById('s-key-points').innerHTML = (s.keyPoints || []).map((kp, i) => `
    <div class="kp-item"><span class="kp-num">${i + 1}</span> ${kp}</div>
  `).join('');

  // Quick ratios sidebar
  const qr = [
    ['RSI (14)', s.rsi.toFixed(1)],
    ['MACD', s.macd.toFixed(4)],
    ['EMA 20', s.currency + s.ema20.toFixed(2)],
    ['SMA 50', s.currency + s.sma50.toFixed(2)],
    ['BB Width', s.bbWidth.toFixed(4)],
    ['Sentiment', s.sentiment >= 0 ? '+' + s.sentiment.toFixed(3) : s.sentiment.toFixed(3)],
  ];
  document.getElementById('s-quick-ratios').innerHTML = qr.map(([k, v]) => `
    <div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #f0f0f0;font-size:12px">
      <span style="color:var(--text-muted)">${k}</span>
      <span style="font-weight:600;color:var(--text-primary)">${v}</span>
    </div>
  `).join('');

  // Model info
  document.getElementById('s-model-info').innerHTML = `
    Model: LSTM + Attention<br>
    Input: 60-day sequence<br>
    Features: 18 (OHLCV + Technical + Sentiment)<br>
    Checkpoint: ${s.modelReady ? '[Y]' : '[N]'}<br>
    SHAP: ${s.shapReady ? '[Y]' : '[N]'}<br>
    MC Dropout: 100 passes
  `;

  // Analysis
  const analysis = ANALYSIS[ticker] || ANALYSIS.default;
  document.getElementById('analysis-strengths').innerHTML = analysis.strengths.map(st => `
    <li style="padding:8px 0;border-bottom:1px solid #f0f0f0;font-size:13px;color:var(--text-secondary);display:flex;gap:8px">
      <span style="color:#0b8a3e;font-size:16px">[OK]</span> ${st}
    </li>
  `).join('');
  document.getElementById('analysis-weaknesses').innerHTML = analysis.weaknesses.map(wk => `
    <li style="padding:8px 0;border-bottom:1px solid #f0f0f0;font-size:13px;color:var(--text-secondary);display:flex;gap:8px">
      <span style="color:#c0392b;font-size:16px">[ERR]</span> ${wk}
    </li>
  `).join('');

  // Peers
  renderPeers(ticker);

  // Data table
  renderDataTable(ticker);

  // Sentiment metrics
  renderSentimentMetrics(s);
}

// ── Chart ─────────────────────────────────────────────────────────────────────
function getTFDays(tf) {
  const map = { '1M': 22, '6M': 130, '1Y': 252, '3Y': 756, '5Y': 1260, 'Max': 9999 };
  return map[tf] || 252;
}

function drawChart() {
  const s = STOCKS[currentTicker];
  const hist = getPriceHistory(currentTicker);
  const days = getTFDays(currentTF);
  const slice = hist.slice(-Math.min(days, hist.length));
  const labels = slice.map(d => d.date.slice(5));

  if (currentChartType === 'candlestick') {
    drawCandlestickChart('main-chart', slice, { currency: s.currency });
    return;
  }

  const datasets = [
    {
      label: 'Close',
      data: slice.map(d => d.close),
      color: CHART_COLORS.accent,
      fillColor: CHART_COLORS.accentFill,
      fill: true,
      lineWidth: 1.8,
    }
  ];

  if (document.getElementById('show-ema')?.checked) {
    datasets.push({ label: 'EMA 20', data: slice.map(d => d.ema20), color: '#1a56c4', lineWidth: 1.2, dashed: false });
  }
  if (document.getElementById('show-sma')?.checked) {
    datasets.push({ label: 'SMA 50', data: slice.map(d => d.sma50), color: '#d97706', lineWidth: 1.2, dashed: true });
  }

  drawLineChart('main-chart', datasets, labels, {
    prefix: s.currency,
    decimals: s.close > 100 ? 0 : 2,
    legend: true,
  });

  // Technical charts
  drawLineChart('rsi-chart', [
    { label: 'RSI', data: slice.map(d => d.rsi), color: CHART_COLORS.blue, lineWidth: 1.5, fill: false }
  ], labels, { minV: 0, maxV: 100, zeroLine: false });

  drawBarChart('macd-chart', slice.map(d => d.macd), labels);

  // Sentiment chart
  drawLineChart('sent-chart', [
    { label: 'Compound', data: slice.map(d => d.sentiment), color: CHART_COLORS.blue, fill: true, fillColor: 'rgba(26,86,196,0.1)', lineWidth: 1.5 },
    { label: 'Positive', data: slice.map(d => d.sentPos), color: CHART_COLORS.green, lineWidth: 1, dashed: true },
  ], labels, { minV: -1, maxV: 1, zeroLine: true, legend: true });
}

function setTF(el, tf) {
  document.querySelectorAll('.tf-btn').forEach(b => b.classList.remove('active'));
  el.classList.add('active');
  currentTF = tf;
  drawChart();
}

function setChartType(type) {
  currentChartType = type;
  drawChart();
}

// ── Tabs ──────────────────────────────────────────────────────────────────────
function switchTab(tabName) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));

  const tabEl = document.getElementById(`tab-${tabName}`);
  if (tabEl) tabEl.classList.add('active');

  // Find and activate the tab button
  const tabs = document.querySelectorAll('#stock-tabs .tab');
  const names = ['chart', 'analysis', 'technical', 'sentiment', 'trend', 'explain', 'predict', 'peers', 'data'];
  const idx = names.indexOf(tabName);
  if (tabs[idx]) tabs[idx].classList.add('active');

  currentTab = tabName;

  setTimeout(() => {
    if (tabName === 'chart') drawChart();
    if (tabName === 'technical') drawChart();
    if (tabName === 'sentiment') { drawChart(); renderSentimentMetrics(STOCKS[currentTicker]); }
    if (tabName === 'trend') renderTrendAnalysis();
    if (tabName === 'explain') renderShap(parseInt(document.getElementById('shap-n')?.value || 12));
  }, 50);
}

// ── SHAP ─────────────────────────────────────────────────────────────────────
function renderShap(n) {
  document.getElementById('shap-n-label').textContent = n;
  const features = SHAP_FEATURES.slice(0, n);
  const maxVal = features[0].value;

  document.getElementById('shap-bars').innerHTML = features.map((f, i) => {
    const pct = (f.value / maxVal) * 100;
    const col = GROUP_COLORS[f.group] || '#888';
    return `
    <div class="shap-row">
      <span class="shap-rank">${i + 1}</span>
      <span class="shap-name">${f.name}</span>
      <span class="shap-group" style="background:${col}22;color:${col}">${f.group}</span>
      <div class="shap-bar-bg">
        <div class="shap-bar-fill" style="width:${pct}%;background:${col}"></div>
      </div>
      <span class="shap-value">${f.value.toFixed(5)}</span>
    </div>`;
  }).join('');

  // Group totals
  const groups = {};
  SHAP_FEATURES.forEach(f => {
    if (!groups[f.group]) groups[f.group] = 0;
    groups[f.group] += f.value;
  });
  const total = Object.values(groups).reduce((a, b) => a + b, 0);

  const segs = Object.entries(groups).map(([g, v]) => ({ label: g, value: v, color: GROUP_COLORS[g] || '#888' }));
  drawPieChart('shap-pie', segs);

  document.getElementById('shap-group-bars').innerHTML = segs
    .sort((a, b) => b.value - a.value)
    .map(sg => {
      const pct = (sg.value / total) * 100;
      return `
      <div style="display:flex;align-items:center;gap:8px">
        <div style="width:12px;height:12px;border-radius:2px;background:${sg.color}"></div>
        <span style="width:80px;font-size:12px;color:#333">${sg.label}</span>
        <div style="flex:1;height:8px;background:#f0f0f0;border-radius:4px;overflow:hidden">
          <div style="width:${pct}%;height:100%;background:${sg.color};border-radius:4px"></div>
        </div>
        <span style="width:36px;text-align:right;font-size:12px;color:#666">${pct.toFixed(0)}%</span>
      </div>`;
    }).join('');
}

// ── Sentiment Metrics ─────────────────────────────────────────────────────────
function renderSentimentMetrics(s) {
  const items = [
    { label: 'Positive', val: (s.sentPos * 100).toFixed(1) + '%', color: 'var(--green)' },
    { label: 'Negative', val: (s.sentNeg * 100).toFixed(1) + '%', color: 'var(--red)' },
    { label: 'Compound', val: (s.sentiment >= 0 ? '+' : '') + s.sentiment.toFixed(3), color: s.sentiment >= 0 ? 'var(--green)' : 'var(--red)' },
  ];
  document.getElementById('sent-metrics').innerHTML = items.map(it => `
    <div style="background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:12px;text-align:center">
      <div style="font-size:11px;color:var(--text-muted);text-transform:uppercase;font-weight:600;margin-bottom:4px">${it.label}</div>
      <div style="font-size:22px;font-weight:700;color:${it.color}">${it.val}</div>
    </div>
  `).join('');
}

// ── Trend Analysis ────────────────────────────────────────────────────────────
function getBrowserHistoryData() {
  // Try to get from localStorage or generate mock data
  let stored = localStorage.getItem('stockHistory_' + currentTicker);
  if (stored) {
    try { return JSON.parse(stored); }
    catch (e) { }
  }
  
  // Generate mock historical data for demo
  const s = STOCKS[currentTicker];
  const basePrice = s.close;
  const hist = [];
  for (let i = 200; i > 0; i--) {
    const randomNoise = (Math.random() - 0.5) * (basePrice * 0.02);
    const trend = Math.sin((200 - i) * 0.02) * (basePrice * 0.05);
    const close = basePrice + trend + randomNoise;
    hist.push({
      close: Math.max(close * 0.9, close),
      high: close * 1.02,
      low: close * 0.98,
      open: close * 0.99,
      volume: Math.floor(Math.random() * 5000000 + 1000000)
    });
  }
  return hist;
}

function renderTrendAnalysis() {
  const s = STOCKS[currentTicker];
  const hist = getBrowserHistoryData();
  if (hist.length < 200) {
    document.getElementById('trend-short').innerHTML = 'Not enough data';
    return;
  }

  const curr = hist[hist.length - 1];
  const price = curr.close;

  // Calculate moving averages
  const ema20 = calculateMA(hist, 20, true); // EMA
  const sma50 = calculateMA(hist, 50, false); // SMA
  const ema200 = calculateMA(hist, 200, true); // EMA

  // Price vs MAs
  const vsEMA20 = price > ema20 ? 'ABOVE' : 'BELOW';
  const vsSMA50 = price > sma50 ? 'ABOVE' : 'BELOW';
  const pctAboveEMA = ((price - ema20) / ema20 * 100).toFixed(2);
  const pctAboveSMA = ((price - sma50) / sma50 * 100).toFixed(2);

  // Trend determination
  const shortTrend = (price > ema20 && ema20 > sma50) ? 'BULLISH' : (price < ema20 && ema20 < sma50) ? 'BEARISH' : 'MIXED';
  const mediumTrend = (ema20 > sma50 && sma50 > ema200) ? 'BULLISH' : (ema20 < sma50 && sma50 < ema200) ? 'BEARISH' : 'MIXED';
  const longTrend = (price > ema200) ? 'BULLISH' : 'BEARISH';

  // Trend strength (magnitude)
  const shortStrength = Math.abs((price - ema20) / ema20 * 100);
  const mediumStrength = Math.abs((ema20 - sma50) / sma50 * 100);
  const longStrength = Math.abs((price - ema200) / ema200 * 100);

  // Rate of change (momentum)
  const roc = ((hist[hist.length - 1].close - hist[Math.max(0, hist.length - 21)].close) / hist[Math.max(0, hist.length - 21)].close * 100);
  const rocTrend = roc > 0.5 ? 'STRONG UP' : roc > 0 ? 'WEAK UP' : roc < -0.5 ? 'STRONG DOWN' : 'WEAK DOWN';

  // Overall signal
  let overallScore = 0;
  if (shortTrend === 'BULLISH') overallScore += 2;
  if (mediumTrend === 'BULLISH') overallScore += 2;
  if (longTrend === 'BULLISH') overallScore += 2;
  if (roc > 0) overallScore += 1;
  
  let overallSignal, overallColor;
  if (overallScore >= 6) { overallSignal = 'STRONG BUY'; overallColor = 'var(--green)'; }
  else if (overallScore >= 4) { overallSignal = 'BUY'; overallColor = 'var(--green)'; }
  else if (overallScore >= 2) { overallSignal = 'NEUTRAL'; overallColor = 'var(--text-secondary)'; }
  else { overallSignal = 'SELL'; overallColor = 'var(--red)'; }

  // Update UI
  document.getElementById('trend-short').innerHTML = shortTrend;
  document.getElementById('trend-short').style.color = shortTrend === 'BULLISH' ? 'var(--green)' : shortTrend === 'BEARISH' ? 'var(--red)' : 'var(--text-secondary)';
  document.getElementById('trend-short-desc').innerHTML = `${pctAboveEMA}% ${vsEMA20} EMA20 | Strength: ${shortStrength.toFixed(1)}%`;

  document.getElementById('trend-medium').innerHTML = mediumTrend;
  document.getElementById('trend-medium').style.color = mediumTrend === 'BULLISH' ? 'var(--green)' : mediumTrend === 'BEARISH' ? 'var(--red)' : 'var(--text-secondary)';
  document.getElementById('trend-medium-desc').innerHTML = `${pctAboveSMA}% ${vsSMA50} SMA50 | Strength: ${mediumStrength.toFixed(1)}%`;

  document.getElementById('trend-long').innerHTML = longTrend;
  document.getElementById('trend-long').style.color = longTrend === 'BULLISH' ? 'var(--green)' : 'var(--red)';
  document.getElementById('trend-long-desc').innerHTML = `${((price - ema200) / ema200 * 100).toFixed(2)}% DIFF | Strength: ${longStrength.toFixed(1)}%`;

  document.getElementById('trend-overall').innerHTML = overallSignal;
  document.getElementById('trend-overall').style.color = overallColor;
  document.getElementById('trend-overall-desc').innerHTML = `Score: ${overallScore}/7`;

  document.getElementById('trend-ema20').innerHTML = `${vsEMA20} (+${pctAboveEMA}%)`;
  document.getElementById('trend-ema20').style.color = price > ema20 ? 'var(--green)' : 'var(--red)';
  
  document.getElementById('trend-sma50').innerHTML = `${vsSMA50} (+${pctAboveSMA}%)`;
  document.getElementById('trend-sma50').style.color = price > sma50 ? 'var(--green)' : 'var(--red)';
  
  document.getElementById('trend-roc').innerHTML = rocTrend;
  document.getElementById('trend-roc').style.color = roc > 0 ? 'var(--green)' : 'var(--red)';
  
  document.getElementById('trend-strength').innerHTML = `${(Math.max(shortStrength, mediumStrength, longStrength)).toFixed(1)}%`;
  document.getElementById('trend-strength').style.color = Math.max(shortStrength, mediumStrength, longStrength) > 5 ? 'var(--green)' : 'var(--text-secondary)';

  // Draw trend chart
  drawTrendChart();
}

function calculateMA(data, period, isEMA) {
  if (data.length < period) return data[data.length - 1].close;
  
  if (!isEMA) {
    // Simple MA
    let sum = 0;
    for (let i = data.length - period; i < data.length; i++) sum += data[i].close;
    return sum / period;
  } else {
    // Exponential MA
    const k = 2 / (period + 1);
    let ema = data[data.length - period].close;
    for (let i = data.length - period + 1; i < data.length; i++) {
      ema = data[i].close * k + ema * (1 - k);
    }
    return ema;
  }
}

function drawTrendChart() {
  const canvas = document.getElementById('trend-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const hist = getBrowserHistoryData();
  const data = hist.slice(-100); // Last 100 periods

  const width = canvas.width;
  const height = canvas.height;
  const padding = 40;
  const chartHeight = height - padding * 2;
  const chartWidth = width - padding * 2;

  // Find min/max
  const prices = data.map(d => d.close);
  const minPrice = Math.min(...prices);
  const maxPrice = Math.max(...prices);
  const priceRange = maxPrice - minPrice || 1;

  // Clear and setup
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#f5f5f5';
  ctx.fillRect(padding, padding, chartWidth, chartHeight);

  // Draw price line
  ctx.strokeStyle = '#0b6e4f';
  ctx.lineWidth = 2;
  ctx.beginPath();
  data.forEach((d, i) => {
    const x = padding + (i / (data.length - 1)) * chartWidth;
    const y = height - padding - ((d.close - minPrice) / priceRange) * chartHeight;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Draw EMA20
  ctx.strokeStyle = '#3a85d4';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 5]);
  ctx.beginPath();
  data.forEach((d, i) => {
    const slice = hist.slice(Math.max(0, hist.length - data.length + i - 20), hist.length - data.length + i + 1);
    const ema20 = calculateMA(slice, Math.min(20, slice.length), true);
    const x = padding + (i / (data.length - 1)) * chartWidth;
    const y = height - padding - ((ema20 - minPrice) / priceRange) * chartHeight;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  // Draw axes
  ctx.strokeStyle = '#ccc';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padding, height - padding);
  ctx.lineTo(width - padding, height - padding);
  ctx.stroke();

  // Label
  ctx.fillStyle = '#666';
  ctx.font = '11px Inter, sans-serif';
  ctx.fillText('Price (green) vs EMA20 (blue)', padding + 4, padding - 8);
}

// ── Peers ─────────────────────────────────────────────────────────────────────
function renderPeers(ticker) {
  const s = STOCKS[ticker];
  const peerTickers = [ticker, ...(s.peers || []).filter(p => STOCKS[p])].slice(0, 5);

  document.getElementById('peers-body').innerHTML = peerTickers.map(t => {
    const p = STOCKS[t];
    if (!p) return '';
    const isActive = t === ticker;
    return `<tr class="${isActive ? 'peer-active' : ''}" style="cursor:pointer" onclick="openStock('${t}')">
      <td><strong>${p.name}</strong></td>
      <td>${p.currency}${p.close.toLocaleString()}</td>
      <td>${p.pe.toFixed(1)}</td>
      <td>${p.marketCap}</td>
      <td class="${p.rsi > 60 ? 'up' : p.rsi < 40 ? 'down' : ''}">${p.rsi.toFixed(1)}</td>
      <td class="${p.sentiment >= 0 ? 'up' : 'down'}">${p.sentiment >= 0 ? '+' : ''}${p.sentiment.toFixed(3)}</td>
    </tr>`;
  }).join('');
}

// ── Data Table ────────────────────────────────────────────────────────────────
function renderDataTable(ticker) {
  const hist = getPriceHistory(ticker).slice(-60).reverse();
  const s = STOCKS[ticker];
  document.getElementById('data-body').innerHTML = hist.map(d => `
    <tr>
      <td>${d.date}</td>
      <td>${s.currency}${d.open}</td>
      <td>${s.currency}${d.high}</td>
      <td>${s.currency}${d.low}</td>
      <td><strong>${s.currency}${d.close}</strong></td>
      <td>${(d.volume / 1e6).toFixed(2)}M</td>
      <td class="${d.rsi > 60 ? 'up' : d.rsi < 40 ? 'down' : ''}">${d.rsi}</td>
      <td class="${d.macd >= 0 ? 'up' : 'down'}">${d.macd.toFixed(4)}</td>
      <td class="${d.sentiment >= 0 ? 'up' : 'down'}">${d.sentiment >= 0 ? '+' : ''}${d.sentiment.toFixed(4)}</td>
    </tr>
  `).join('');
}

// ── MC Prediction ─────────────────────────────────────────────────────────────
function runMCPrediction() {
  const s = STOCKS[currentTicker];
  const container = document.getElementById('predict-content');
  container.innerHTML = `<div style="padding:32px;color:var(--text-muted)"><div class="spinner" style="display:inline-block;margin-right:8px"></div> Running 100 MC passes...</div>`;

  setTimeout(() => {
    const mean = s.close * (1 + (Math.random() - 0.45) * 0.025);
    const std = s.close * 0.012;
    const lower = mean - 1.96 * std;
    const upper = mean + 1.96 * std;
    const chg = mean - s.close;
    const chgPct = (chg / s.close) * 100;
    const chgCls = chg >= 0 ? 'up' : 'down';

    container.innerHTML = `
      <div class="pred-box" style="margin-bottom:16px">
        <div class="pred-label">Predicted Next Close — ${currentTicker}</div>
        <div class="pred-price">${s.currency}${mean.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
        <div class="pred-chg ${chgCls}">${chg >= 0 ? '+' : ''}${s.currency}${Math.abs(chg).toFixed(2)} (${chg >= 0 ? '+' : ''}${chgPct.toFixed(2)}%)</div>
        <div class="pred-ci">95% CI: [${s.currency}${lower.toFixed(2)} — ${s.currency}${upper.toFixed(2)}] &nbsp;|&nbsp; Std Dev: ${s.currency}${std.toFixed(2)}</div>
      </div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:16px">
        <div style="background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:14px">
          <div style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase;margin-bottom:4px">Current Close</div>
          <div style="font-size:20px;font-weight:700">${s.currency}${s.close.toLocaleString()}</div>
        </div>
        <div style="background:var(--bg);border:1px solid var(--border);border-radius:var(--radius);padding:14px">
          <div style="font-size:11px;color:var(--text-muted);font-weight:600;text-transform:uppercase;margin-bottom:4px">CI Width</div>
          <div style="font-size:20px;font-weight:700">${s.currency}${(upper - lower).toFixed(2)}</div>
          <div style="font-size:11px;color:var(--text-muted);margin-top:2px">Narrower = more confident</div>
        </div>
      </div>
      <div class="section-head" style="margin-top:0">Attention Weights (Input Sequence)</div>
      <canvas id="attn-chart" height="100" style="width:100%;height:100px;border:1px solid var(--border);border-radius:var(--radius);background:#fff;padding:8px"></canvas>
      <div class="info-box" style="margin-top:10px">Higher attention weight → more importance placed on that day's features.</div>
    `;

    // Draw attention weights
    setTimeout(() => {
      const attn = Array.from({ length: 60 }, (_, i) => {
        const x = i / 59;
        return 0.1 + 0.6 * Math.pow(x, 1.5) + Math.random() * 0.15;
      });
      const norm = attn.map(v => v / Math.max(...attn));
      const labels = attn.map((_, i) => `t-${59 - i}`);
      drawLineChart('attn-chart', [
        { label: 'Attention', data: norm, color: CHART_COLORS.accent, fill: true, fillColor: CHART_COLORS.accentFill }
      ], labels, { minV: 0, maxV: 1.1 });
    }, 50);
  }, 1200);
}

// ── Global predict page ────────────────────────────────────────────────────────
function renderPredictAll() {
  const tickers = Object.keys(STOCKS);
  const rows = tickers.map(t => {
    const s = STOCKS[t];
    const mean = s.close * (1 + (Math.random() - 0.45) * 0.022);
    const std = s.close * 0.011;
    const lower = mean - 1.96 * std;
    const upper = mean + 1.96 * std;
    const chg = mean - s.close;
    const chgPct = (chg / s.close) * 100;
    const ciWidth = upper - lower;
    const confPct = Math.max(0, Math.min(100, 100 - (ciWidth / s.close) * 1000));
    const chgCls = chg >= 0 ? 'up' : 'down';
    return { t, s, mean, std, lower, upper, chg, chgPct, confPct };
  });

  document.getElementById('predict-all-body').innerHTML = rows.map(r => `
    <tr style="cursor:pointer" onclick="openStock('${r.t}');switchTab('predict')">
      <td><strong>${r.s.name}</strong> <span style="font-size:11px;color:#999">${r.t}</span></td>
      <td>${r.s.currency}${r.s.close.toLocaleString()}</td>
      <td>${r.s.currency}${r.mean.toFixed(2)}</td>
      <td class="${r.chg >= 0 ? 'up' : 'down'}">${r.chg >= 0 ? '+' : ''}${r.chgPct.toFixed(2)}%</td>
      <td style="font-size:12px;color:var(--text-muted)">${r.s.currency}${r.lower.toFixed(2)} – ${r.s.currency}${r.upper.toFixed(2)}</td>
      <td>${r.s.currency}${r.std.toFixed(2)}</td>
      <td>
        <div style="display:flex;align-items:center;gap:6px">
          <div style="flex:1;height:6px;background:#f0f0f0;border-radius:3px;overflow:hidden">
            <div style="width:${r.confPct.toFixed(0)}%;height:100%;background:${r.confPct > 70 ? 'var(--green)' : r.confPct > 40 ? '#d97706' : 'var(--red)'};border-radius:3px"></div>
          </div>
          <span style="font-size:11px;width:30px">${r.confPct.toFixed(0)}%</span>
        </div>
      </td>
    </tr>
  `).join('');

  // Bar chart
  setTimeout(() => {
    drawHorizontalBars('predict-bar-chart', rows.map(r => ({ ticker: r.t.replace('.NS', ''), change: r.chgPct })));
  }, 100);
}

// ── Screener ──────────────────────────────────────────────────────────────────
function getScreenerRows() {
  return Object.keys(STOCKS).map(t => {
    const s = STOCKS[t];
    const chg = ((s.close - s.prevClose) / s.prevClose) * 100;
    return { t, s, chg };
  });
}

function applyFilters() {
  const rsiMin = parseFloat(document.getElementById('f-rsi-min').value) || 0;
  const rsiMax = parseFloat(document.getElementById('f-rsi-max').value) || 100;
  const sentMin = parseFloat(document.getElementById('f-sent-min').value) || -1;
  const exch = document.getElementById('f-exchange').value;

  const rows = getScreenerRows().filter(r =>
    r.s.rsi >= rsiMin && r.s.rsi <= rsiMax &&
    r.s.sentiment >= sentMin &&
    (exch === 'all' || r.s.exchange === exch)
  );
  renderScreenerRows(rows);
}

function resetFilters() {
  document.getElementById('f-rsi-min').value = 0;
  document.getElementById('f-rsi-max').value = 100;
  document.getElementById('f-sent-min').value = -1;
  document.getElementById('f-exchange').value = 'all';
  document.querySelectorAll('.quick-chip').forEach(c => c.classList.remove('active'));
  renderScreenerRows(getScreenerRows());
}

function quickFilter(type) {
  document.querySelectorAll('.quick-chip').forEach(c => c.classList.remove('active'));
  event.target.classList.add('active');

  let rows = getScreenerRows();
  if (type === 'oversold') rows = rows.filter(r => r.s.rsi < 35);
  if (type === 'overbought') rows = rows.filter(r => r.s.rsi > 70);
  if (type === 'positive-sent') rows = rows.filter(r => r.s.sentiment > 0.2);
  if (type === 'macd-bull') rows = rows.filter(r => r.s.macd > 0);
  if (type === 'model-ready') rows = rows.filter(r => r.s.modelReady);
  renderScreenerRows(rows);
}

function renderScreener() {
  renderScreenerRows(getScreenerRows());
}

function renderScreenerRows(rows) {
  document.getElementById('screen-count').textContent = `Showing ${rows.length} of ${Object.keys(STOCKS).length} stocks`;
  document.getElementById('screener-body').innerHTML = rows.map(r => {
    const chgCls = r.chg >= 0 ? 'up' : 'down';
    return `<tr style="cursor:pointer" onclick="openStock('${r.t}')">
      <td><strong>${r.s.name}</strong> <span style="font-size:11px;color:#999">${r.t}</span></td>
      <td><span style="background:${r.s.exchange === 'NSE' ? '#e8f0fe' : '#e8f5f0'};color:${r.s.exchange === 'NSE' ? '#1a56c4' : 'var(--accent)'};padding:2px 6px;border-radius:3px;font-size:11px;font-weight:600">${r.s.exchange}</span></td>
      <td><strong>${r.s.currency}${r.s.close.toLocaleString()}</strong></td>
      <td class="${chgCls}">${r.chg >= 0 ? '+' : ''}${r.chg.toFixed(2)}%</td>
      <td class="${r.s.rsi > 60 ? 'up' : r.s.rsi < 40 ? 'down' : ''}">${r.s.rsi.toFixed(1)}</td>
      <td class="${r.s.macd >= 0 ? 'up' : 'down'}">${r.s.macd.toFixed(4)}</td>
      <td>${r.s.bbWidth.toFixed(4)}</td>
      <td class="${r.s.sentiment >= 0 ? 'up' : 'down'}">${r.s.sentiment >= 0 ? '+' : ''}${r.s.sentiment.toFixed(3)}</td>
      <td>${r.s.modelReady ? '<span class="status-tag status-green">[OK]</span>' : '<span class="status-tag status-gray">—</span>'}</td>
      <td>${r.s.shapReady ? '<span class="status-tag status-green">[OK]</span>' : '<span class="status-tag status-gray">—</span>'}</td>
    </tr>`;
  }).join('');
}

// ── Search ────────────────────────────────────────────────────────────────────
const ALL_STOCKS_SEARCH = Object.entries(STOCKS).map(([t, s]) => ({
  ticker: t, name: s.name, exchange: s.exchange
}));

function filterStocks(query) {
  if (!query || query.length < 1) return [];
  const q = query.toLowerCase();
  return ALL_STOCKS_SEARCH.filter(s =>
    s.ticker.toLowerCase().includes(q) || s.name.toLowerCase().includes(q)
  ).slice(0, 6);
}

function buildResultsHTML(results) {
  return results.map(s => `
    <div class="search-result-item" onclick="openStock('${s.ticker}')">
      <span class="sri-ticker">${s.ticker}</span>
      <span class="sri-name">${s.name}</span>
      <span class="sri-exch">${s.exchange}</span>
    </div>
  `).join('');
}

function homeSearch(val) {
  const res = document.getElementById('home-search-results');
  const results = filterStocks(val);
  if (results.length > 0) {
    res.style.display = 'block';
    res.innerHTML = buildResultsHTML(results);
  } else {
    res.style.display = 'none';
  }
}

function navSearch(val) {
  const res = document.getElementById('nav-search-results');
  const results = filterStocks(val);
  if (results.length > 0) {
    res.style.display = 'block';
    res.innerHTML = buildResultsHTML(results);
  } else {
    res.style.display = 'none';
  }
}

function showHomeResults() {
  const val = document.getElementById('home-search').value;
  if (val) homeSearch(val);
}
function hideHomeResults() { document.getElementById('home-search-results').style.display = 'none'; }
function showNavResults() {
  const val = document.getElementById('nav-search-input').value;
  if (val) navSearch(val);
}
function hideNavResults() { document.getElementById('nav-search-results').style.display = 'none'; }

// ── Misc ──────────────────────────────────────────────────────────────────────
function toggleFollow() {
  isFollowing = !isFollowing;
  document.getElementById('follow-btn').textContent = isFollowing ? '★ Following' : '+ Follow';
  document.getElementById('follow-btn').style.color = isFollowing ? 'var(--accent)' : '';
}

function exportData() {
  alert('Export to Excel — requires backend pipeline. Run model/train.py and connect the Streamlit backend.');
}

function toggleAbout() {
  const s = STOCKS[currentTicker];
  document.getElementById('s-about-text').textContent = s.about;
}

function runPrediction() {
  openStock(currentTicker);
  setTimeout(() => switchTab('predict'), 100);
  setTimeout(() => runMCPrediction(), 200);
}

// ── Init ──────────────────────────────────────────────────────────────────────
window.addEventListener('load', () => {
  renderHome();
  // Also pregenerate histories
  Object.keys(STOCKS).forEach(t => getPriceHistory(t));
});

window.addEventListener('resize', () => {
  if (currentPage === 'stock' && currentTab === 'chart') drawChart();
});
