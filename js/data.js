// ── Mock Stock Data ──────────────────────────────────────────────────────────
const STOCKS = {
  'AAPL': {
    name: 'Apple Inc.',
    exchange: 'NASDAQ',
    currency: '$',
    sector: 'Technology',
    website: 'apple.com',
    about: 'Apple Inc. designs, manufactures and markets smartphones, personal computers, tablets, wearables and accessories, and sells a variety of related services. The Company\'s products include iPhone, Mac, iPad, Apple Watch, and Apple TV.',
    keyPoints: [
      'iPhone accounts for ~52% of revenue (FY24)',
      'Services segment growing at 13% YoY',
      'Largest company by market cap globally',
      'Strong free cash flow of $100B+ annually',
    ],
    close: 213.49,
    prevClose: 211.12,
    high52: 237.49,
    low52: 164.08,
    marketCap: '3.26T',
    pe: 34.2,
    bookValue: 4.89,
    divYield: 0.51,
    roce: 136.2,
    roe: 147.5,
    faceValue: 0.00001,
    rsi: 52.3,
    macd: 1.24,
    macdSignal: 0.98,
    ema20: 211.40,
    sma50: 208.75,
    bbWidth: 0.048,
    sentiment: 0.32,
    sentPos: 0.61,
    sentNeg: 0.12,
    sentNeu: 0.27,
    modelReady: true,
    shapReady: true,
    peers: ['MSFT', 'GOOGL', 'NVDA'],
  },
  'MSFT': {
    name: 'Microsoft Corporation',
    exchange: 'NASDAQ',
    currency: '$',
    sector: 'Technology',
    website: 'microsoft.com',
    about: 'Microsoft Corporation develops, licenses, and supports software, services, devices, and solutions worldwide. The company operates through Productivity and Business Processes, Intelligent Cloud, and More Personal Computing segments.',
    keyPoints: [
      'Azure cloud revenue growing 29% YoY',
      'Copilot AI integration across Office 365',
      'Gaming segment expanded via Activision acquisition',
      'Enterprise software dominance with 90%+ renewal rates',
    ],
    close: 415.80,
    prevClose: 418.22,
    high52: 468.35,
    low52: 344.79,
    marketCap: '3.09T',
    pe: 37.4,
    bookValue: 39.2,
    divYield: 0.73,
    roce: 38.7,
    roe: 35.8,
    faceValue: 0.00001,
    rsi: 48.7,
    macd: -0.82,
    macdSignal: -0.34,
    ema20: 419.30,
    sma50: 422.10,
    bbWidth: 0.041,
    sentiment: 0.28,
    sentPos: 0.55,
    sentNeg: 0.18,
    sentNeu: 0.27,
    modelReady: true,
    shapReady: true,
    peers: ['AAPL', 'GOOGL', 'NVDA'],
  },
  'GOOGL': {
    name: 'Alphabet Inc.',
    exchange: 'NASDAQ',
    currency: '$',
    sector: 'Technology',
    website: 'abc.xyz',
    about: 'Alphabet Inc. is an American multinational technology conglomerate holding company. Its primary business is Google, which includes internet-related services and products such as Search, Cloud computing, software, and hardware.',
    keyPoints: [
      'Google Search maintains 91% global market share',
      'YouTube ad revenue ~$34B annually',
      'Google Cloud growing 28% YoY',
      'Gemini AI integration across all products',
    ],
    close: 168.90,
    prevClose: 166.45,
    high52: 207.05,
    low52: 142.66,
    marketCap: '2.08T',
    pe: 22.1,
    bookValue: 22.4,
    divYield: 0.51,
    roce: 29.4,
    roe: 27.2,
    faceValue: 0.001,
    rsi: 61.2,
    macd: 2.10,
    macdSignal: 1.68,
    ema20: 165.80,
    sma50: 162.90,
    bbWidth: 0.053,
    sentiment: 0.19,
    sentPos: 0.48,
    sentNeg: 0.22,
    sentNeu: 0.30,
    modelReady: true,
    shapReady: true,
    peers: ['AAPL', 'MSFT', 'NVDA'],
  },
  'NVDA': {
    name: 'NVIDIA Corporation',
    exchange: 'NASDAQ',
    currency: '$',
    sector: 'Semiconductors',
    website: 'nvidia.com',
    about: 'NVIDIA Corporation provides graphics, and compute and networking solutions in the United States, Taiwan, China, and internationally. Its Data Center segment includes compute and networking solutions for AI, HPC and accelerated computing.',
    keyPoints: [
      'H100/H200 GPU dominance in AI training market',
      'Data Center revenue grew 427% YoY in FY24',
      'CUDA ecosystem creates strong moat',
      'Blackwell architecture shipments ramping up',
    ],
    close: 109.02,
    prevClose: 104.75,
    high52: 153.13,
    low52: 60.07,
    marketCap: '2.67T',
    pe: 48.2,
    bookValue: 5.17,
    divYield: 0.04,
    roce: 89.3,
    roe: 121.4,
    faceValue: 0.001,
    rsi: 68.4,
    macd: 3.85,
    macdSignal: 2.94,
    ema20: 104.20,
    sma50: 98.75,
    bbWidth: 0.092,
    sentiment: 0.54,
    sentPos: 0.72,
    sentNeg: 0.08,
    sentNeu: 0.20,
    modelReady: true,
    shapReady: true,
    peers: ['AAPL', 'MSFT', 'AMD'],
  },
  'TCS.NS': {
    name: 'Tata Consultancy Services',
    exchange: 'NSE',
    currency: '₹',
    sector: 'IT Services',
    website: 'tcs.com',
    about: 'Tata Consultancy Services Limited is an Indian multinational information technology services and consulting company. It is a subsidiary of the Tata Group and operates in 150+ countries.',
    keyPoints: [
      'Revenue of ₹2,40,893 crore in FY24',
      'BFSI remains largest vertical at 28%',
      'Order book at all-time high of $42.7B',
      'Attrition rate down to 12.5%',
    ],
    close: 3482.50,
    prevClose: 3520.10,
    high52: 4592.25,
    low52: 3056.05,
    marketCap: '12,62,435 Cr',
    pe: 28.4,
    bookValue: 184.2,
    divYield: 1.89,
    roce: 52.3,
    roe: 48.9,
    faceValue: 1,
    rsi: 38.2,
    macd: -14.20,
    macdSignal: -10.80,
    ema20: 3540.10,
    sma50: 3680.45,
    bbWidth: 0.039,
    sentiment: 0.08,
    sentPos: 0.41,
    sentNeg: 0.28,
    sentNeu: 0.31,
    modelReady: true,
    shapReady: true,
    peers: ['INFY.NS', 'WIPRO.NS', 'HCL.NS'],
  },
  'RELIANCE.NS': {
    name: 'Reliance Industries Ltd',
    exchange: 'NSE',
    currency: '₹',
    sector: 'Conglomerate',
    website: 'ril.com',
    about: 'Reliance Industries Limited is an Indian multinational conglomerate company headquartered in Mumbai. Its business segments include Retail, Digital Services (Jio), Oil to Chemicals, and Oil & Gas Exploration.',
    keyPoints: [
      'Jio subscriber base exceeds 490 million',
      'Reliance Retail — India\'s largest retailer',
      'New Energy investments of $10B over 3 years',
      '5G rollout complete across India',
    ],
    close: 1298.75,
    prevClose: 1281.40,
    high52: 1608.95,
    low52: 1115.55,
    marketCap: '17,55,210 Cr',
    pe: 24.1,
    bookValue: 556.8,
    divYield: 0.39,
    roce: 11.2,
    roe: 9.8,
    faceValue: 10,
    rsi: 55.8,
    macd: 8.45,
    macdSignal: 6.20,
    ema20: 1285.40,
    sma50: 1264.90,
    bbWidth: 0.044,
    sentiment: 0.22,
    sentPos: 0.52,
    sentNeg: 0.18,
    sentNeu: 0.30,
    modelReady: true,
    shapReady: false,
    peers: ['TATASTEEL.NS', 'ADANIPORTS.NS'],
  },
};

// Generate synthetic price history (simulate realistic OHLCV)
function generatePriceHistory(baseClose, days = 400, volatility = 0.015) {
  const data = [];
  let price = baseClose * (1 - Math.random() * 0.15);
  const now = new Date();

  for (let i = days; i >= 0; i--) {
    const date = new Date(now);
    date.setDate(date.getDate() - i);
    if (date.getDay() === 0 || date.getDay() === 6) continue;

    const change = (Math.random() - 0.48) * volatility;
    price = price * (1 + change);
    const open = price * (1 + (Math.random() - 0.5) * 0.005);
    const high = Math.max(price, open) * (1 + Math.random() * 0.008);
    const low = Math.min(price, open) * (1 - Math.random() * 0.008);
    const volume = Math.floor((500000 + Math.random() * 2000000));

    // RSI simulation
    const rsi = 35 + Math.random() * 45;
    const macd = (Math.random() - 0.5) * 4;
    const ema20 = price * (1 + (Math.random() - 0.5) * 0.01);
    const sma50 = price * (1 + (Math.random() - 0.5) * 0.015);
    const bbUpper = price * 1.02;
    const bbLower = price * 0.98;
    const sentiment = (Math.random() - 0.3) * 0.8;

    data.push({
      date: date.toISOString().slice(0, 10),
      open: +open.toFixed(2),
      high: +high.toFixed(2),
      low: +low.toFixed(2),
      close: +price.toFixed(2),
      volume,
      rsi: +rsi.toFixed(1),
      macd: +macd.toFixed(4),
      macdSignal: +(macd * 0.8).toFixed(4),
      ema20: +ema20.toFixed(2),
      sma50: +sma50.toFixed(2),
      bbUpper: +bbUpper.toFixed(2),
      bbLower: +bbLower.toFixed(2),
      sentiment: +sentiment.toFixed(4),
      sentPos: +(0.3 + Math.random() * 0.5).toFixed(4),
      sentNeg: +(Math.random() * 0.3).toFixed(4),
    });
  }
  // Force last close to match stock data
  if (data.length > 0) {
    data[data.length - 1].close = STOCKS[Object.keys(STOCKS).find(k => STOCKS[k].close === baseClose) || 'AAPL']?.close || data[data.length - 1].close;
  }
  return data;
}

// Cache price histories
const HISTORY_CACHE = {};
function getPriceHistory(ticker) {
  if (!HISTORY_CACHE[ticker]) {
    const s = STOCKS[ticker];
    HISTORY_CACHE[ticker] = generatePriceHistory(s.close, 400, ticker.endsWith('.NS') ? 0.012 : 0.018);
  }
  return HISTORY_CACHE[ticker];
}

// SHAP feature importance (mock)
const SHAP_FEATURES = [
  { name: 'RSI', group: 'Technical', value: 0.0482 },
  { name: 'sent_compound', group: 'Sentiment', value: 0.0441 },
  { name: 'Close', group: 'OHLCV', value: 0.0398 },
  { name: 'MACD', group: 'Technical', value: 0.0374 },
  { name: 'BB_Width', group: 'Technical', value: 0.0352 },
  { name: 'EMA_20', group: 'Technical', value: 0.0341 },
  { name: 'Volume', group: 'OHLCV', value: 0.0318 },
  { name: 'sent_positive', group: 'Sentiment', value: 0.0296 },
  { name: 'SMA_50', group: 'Technical', value: 0.0278 },
  { name: 'High', group: 'OHLCV', value: 0.0255 },
  { name: 'MACD_Signal', group: 'Technical', value: 0.0241 },
  { name: 'Low', group: 'OHLCV', value: 0.0238 },
  { name: 'sent_negative', group: 'Sentiment', value: 0.0224 },
  { name: 'BB_Upper', group: 'Technical', value: 0.0218 },
  { name: 'Open', group: 'OHLCV', value: 0.0212 },
  { name: 'BB_Lower', group: 'Technical', value: 0.0198 },
  { name: 'MACD_Hist', group: 'Technical', value: 0.0185 },
  { name: 'sent_neutral', group: 'Sentiment', value: 0.0171 },
];

const GROUP_COLORS = {
  'Technical': '#0b6e4f',
  'Sentiment': '#c0392b',
  'OHLCV': '#1a56c4',
  'Other': '#888888',
};

// Market index data
const MARKET_DATA = [
  { name: 'NIFTY 50', val: '22,519', chg: '+0.48%', up: true },
  { name: 'SENSEX', val: '74,227', chg: '+0.41%', up: true },
  { name: 'NASDAQ', val: '17,302', chg: '-0.32%', up: false },
  { name: 'S&P 500', val: '5,282', chg: '+0.13%', up: true },
  { name: 'USD/INR', val: '83.94', chg: '+0.08%', up: false },
  { name: 'Gold', val: '$3,341', chg: '+0.22%', up: true },
];

// Analysis strengths/weaknesses
const ANALYSIS = {
  'AAPL': {
    strengths: [
      'Strong free cash flow generation of $100B+ annually',
      'Premium brand commanding above-industry margins',
      'Expanding high-margin Services segment (28% gross margins)',
      'Robust balance sheet with $65B+ in net cash',
    ],
    weaknesses: [
      'Heavy iPhone revenue concentration (~52% of total)',
      'China revenue exposure and geopolitical risk',
      'Valuation premium (34x P/E) vs sector average of 28x',
    ],
  },
  default: {
    strengths: [
      'Consistent revenue growth over past 5 years',
      'Strong brand recognition in its sector',
      'Healthy free cash flow generation',
    ],
    weaknesses: [
      'Elevated valuation vs. historical averages',
      'Macroeconomic sensitivity',
    ],
  },
};
