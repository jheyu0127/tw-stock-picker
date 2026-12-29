// 內建台股熱門清單（上市、上櫃、ETF），用於免打字點擊快選
// 價格為參考價，使用者可透過快捷按鈕微調，無需打字
const TW_SECTORS = [
  { id: 'radar', label: '長短線發送觀察', icon: '📡' },
  { id: 'all', label: '全部熱門', icon: '🔥' },
  { id: 'recent', label: '最近常用', icon: '⭐' },
  { id: 'etf', label: 'ETF / 高股息', icon: '💰' },
  { id: 'semi', label: '半導體', icon: '🔬' },
  { id: 'ai', label: 'AI 伺服器', icon: '🤖' },
  { id: 'finance', label: '金融股', icon: '🏦' },
  { id: 'shipping', label: '航運航空', icon: '🚢' },
  { id: 'power', label: '重電能源', icon: '⚡' },
  { id: 'tech', label: '電子零組件', icon: '💻' },
  { id: 'bio', label: '生技醫療', icon: '💊' },
  { id: 'trad', label: '傳產電信', icon: '🏭' }
];

const QUICK_FILTERS = [
  { id: 'all', label: '不限條件' },
  { id: 'leader', label: '權值龍頭' },
  { id: 'dividend', label: '高股息' },
  { id: 'ai_theme', label: 'AI 概念' },
  { id: 'under50', label: '銅板股 (<50元)' },
  { id: 'under100', label: '百元內 (<100元)' }
];

const PICK_REASONS = [
  { id: 'breakout', label: '突破前高', icon: '📈' },
  { id: 'inst_buy', label: '法人連買', icon: '🏛️' },
  { id: 'high_yield', label: '高殖利率', icon: '💰' },
  { id: 'ai_trend', label: 'AI 題材', icon: '🤖' },
  { id: 'rebound', label: '跌深反彈', icon: '🔄' },
  { id: 'rev_high', label: '營收創高', icon: '📊' },
  { id: 'long_term', label: '長期存股', icon: '💎' },
  { id: 'tech_bull', label: '技術面多頭', icon: '🚀' },
  { id: 'short_term', label: '短線價差', icon: '⚡' },
  { id: 'news', label: '消息面利多', icon: '📰' }
];

const TW_STOCKS = [
  // ETF / 高股息
  { code: '0050', name: '元大台灣50', sector: 'etf', price: 195.0, tags: ['leader'] },
  { code: '0056', name: '元大高股息', sector: 'etf', price: 37.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '00878', name: '國泰永續高股息', sector: 'etf', price: 22.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '00919', name: '群益台灣精選高息', sector: 'etf', price: 23.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '00929', name: '復華台灣科技優息', sector: 'etf', price: 18.6, tags: ['dividend', 'under50', 'under100'] },
  { code: '006208', name: '富邦台50', sector: 'etf', price: 112.0, tags: ['leader'] },
  { code: '00713', name: '元大台灣高息低波', sector: 'etf', price: 54.5, tags: ['dividend', 'under100'] },
  { code: '00940', name: '元大台灣價值高息', sector: 'etf', price: 9.6, tags: ['dividend', 'under50', 'under100'] },
  { code: '00939', name: '統一台灣高息動能', sector: 'etf', price: 14.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '00679B', name: '元大美債20年', sector: 'etf', price: 29.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '00687B', name: '國泰20年美債', sector: 'etf', price: 30.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '00937B', name: '群益ESG投等債20+', sector: 'etf', price: 15.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '00757', name: '統一FANG+', sector: 'etf', price: 98.5, tags: ['ai_theme', 'under100'] },
  { code: '00881', name: '國泰台灣5G+', sector: 'etf', price: 24.2, tags: ['ai_theme', 'under50', 'under100'] },

  // 半導體
  { code: '2330', name: '台積電', sector: 'semi', price: 1050.0, tags: ['leader', 'ai_theme'] },
  { code: '2454', name: '聯發科', sector: 'semi', price: 1350.0, tags: ['leader', 'ai_theme'] },
  { code: '2303', name: '聯電', sector: 'semi', price: 46.5, tags: ['leader', 'dividend', 'under50', 'under100'] },
  { code: '3711', name: '日月光投控', sector: 'semi', price: 162.0, tags: ['leader', 'ai_theme'] },
  { code: '3034', name: '聯詠', sector: 'semi', price: 515.0, tags: ['dividend'] },
  { code: '2379', name: '瑞昱', sector: 'semi', price: 520.0, tags: ['dividend'] },
  { code: '3661', name: '世芯-KY', sector: 'semi', price: 2650.0, tags: ['ai_theme'] },
  { code: '3443', name: '創意', sector: 'semi', price: 1320.0, tags: ['ai_theme'] },
  { code: '5347', name: '世界', sector: 'semi', price: 96.0, tags: ['under100'] },
  { code: '6770', name: '力積電', sector: 'semi', price: 19.5, tags: ['under50', 'under100'] },
  { code: '2408', name: '南亞科', sector: 'semi', price: 38.0, tags: ['under50', 'under100'] },
  { code: '2344', name: '華邦電', sector: 'semi', price: 18.2, tags: ['under50', 'under100'] },
  { code: '6488', name: '環球晶', sector: 'semi', price: 395.0, tags: [] },
  { code: '3131', name: '弘塑', sector: 'semi', price: 1450.0, tags: ['ai_theme'] },
  { code: '3583', name: '辛耘', sector: 'semi', price: 390.0, tags: ['ai_theme'] },

  // AI 伺服器
  { code: '2317', name: '鴻海', sector: 'ai', price: 198.0, tags: ['leader', 'ai_theme'] },
  { code: '2382', name: '廣達', sector: 'ai', price: 295.0, tags: ['leader', 'ai_theme'] },
  { code: '3231', name: '緯創', sector: 'ai', price: 112.0, tags: ['ai_theme'] },
  { code: '6669', name: '緯穎', sector: 'ai', price: 2280.0, tags: ['ai_theme'] },
  { code: '2356', name: '英業達', sector: 'ai', price: 48.5, tags: ['ai_theme', 'under50', 'under100'] },
  { code: '2376', name: '技嘉', sector: 'ai', price: 285.0, tags: ['ai_theme'] },
  { code: '2377', name: '微星', sector: 'ai', price: 182.0, tags: ['ai_theme'] },
  { code: '3017', name: '奇鋐', sector: 'ai', price: 620.0, tags: ['ai_theme'] },
  { code: '3324', name: '雙鴻', sector: 'ai', price: 680.0, tags: ['ai_theme'] },
  { code: '2357', name: '華碩', sector: 'ai', price: 590.0, tags: ['ai_theme', 'dividend'] },
  { code: '4938', name: '和碩', sector: 'ai', price: 96.5, tags: ['dividend', 'under100'] },
  { code: '2324', name: '仁寶', sector: 'ai', price: 37.2, tags: ['dividend', 'under50', 'under100'] },
  { code: '2301', name: '光寶科', sector: 'ai', price: 105.0, tags: ['ai_theme', 'dividend'] },
  { code: '2308', name: '台達電', sector: 'ai', price: 410.0, tags: ['leader', 'ai_theme'] },

  // 金融股
  { code: '2881', name: '富邦金', sector: 'finance', price: 91.5, tags: ['leader', 'dividend', 'under100'] },
  { code: '2882', name: '國泰金', sector: 'finance', price: 68.5, tags: ['leader', 'dividend', 'under100'] },
  { code: '2891', name: '中信金', sector: 'finance', price: 38.2, tags: ['leader', 'dividend', 'under50', 'under100'] },
  { code: '2886', name: '兆豐金', sector: 'finance', price: 39.5, tags: ['leader', 'dividend', 'under50', 'under100'] },
  { code: '2884', name: '玉山金', sector: 'finance', price: 27.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '2892', name: '第一金', sector: 'finance', price: 27.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '5880', name: '合庫金', sector: 'finance', price: 25.2, tags: ['dividend', 'under50', 'under100'] },
  { code: '2880', name: '華南金', sector: 'finance', price: 26.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '2885', name: '元大金', sector: 'finance', price: 33.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '2890', name: '永豐金', sector: 'finance', price: 23.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '2883', name: '凱基金', sector: 'finance', price: 17.2, tags: ['dividend', 'under50', 'under100'] },
  { code: '2887', name: '台新金', sector: 'finance', price: 17.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '2801', name: '彰銀', sector: 'finance', price: 18.0, tags: ['dividend', 'under50', 'under100'] },
  { code: '2834', name: '臺企銀', sector: 'finance', price: 15.4, tags: ['dividend', 'under50', 'under100'] },

  // 航運航空
  { code: '2603', name: '長榮', sector: 'shipping', price: 225.0, tags: ['leader', 'dividend'] },
  { code: '2609', name: '陽明', sector: 'shipping', price: 74.5, tags: ['under100'] },
  { code: '2615', name: '萬海', sector: 'shipping', price: 85.0, tags: ['under100'] },
  { code: '2618', name: '長榮航', sector: 'shipping', price: 43.5, tags: ['under50', 'under100'] },
  { code: '2610', name: '華航', sector: 'shipping', price: 25.4, tags: ['under50', 'under100'] },
  { code: '2637', name: '慧洋-KY', sector: 'shipping', price: 64.0, tags: ['under100'] },
  { code: '2606', name: '裕民', sector: 'shipping', price: 56.5, tags: ['under100'] },

  // 重電能源
  { code: '1519', name: '華城', sector: 'power', price: 560.0, tags: ['ai_theme'] },
  { code: '1513', name: '中興電', sector: 'power', price: 162.0, tags: [] },
  { code: '1503', name: '士電', sector: 'power', price: 215.0, tags: [] },
  { code: '1514', name: '亞力', sector: 'power', price: 112.0, tags: [] },
  { code: '1605', name: '華新', sector: 'power', price: 28.5, tags: ['under50', 'under100'] },
  { code: '1609', name: '大亞', sector: 'power', price: 45.2, tags: ['under50', 'under100'] },
  { code: '6806', name: '森崴能源', sector: 'power', price: 118.0, tags: [] },

  // 電子零組件
  { code: '2345', name: '智邦', sector: 'tech', price: 660.0, tags: ['ai_theme'] },
  { code: '2368', name: '金像電', sector: 'tech', price: 225.0, tags: ['ai_theme'] },
  { code: '2383', name: '台光電', sector: 'tech', price: 540.0, tags: ['ai_theme'] },
  { code: '3037', name: '欣興', sector: 'tech', price: 148.0, tags: ['ai_theme'] },
  { code: '2327', name: '國巨', sector: 'tech', price: 560.0, tags: ['leader'] },
  { code: '3008', name: '大立光', sector: 'tech', price: 2550.0, tags: ['leader'] },
  { code: '2474', name: '可成', sector: 'tech', price: 218.0, tags: ['dividend'] },
  { code: '2353', name: '宏碁', sector: 'tech', price: 40.5, tags: ['under50', 'under100'] },
  { code: '2409', name: '友達', sector: 'tech', price: 15.8, tags: ['under50', 'under100'] },
  { code: '3481', name: '群創', sector: 'tech', price: 14.9, tags: ['under50', 'under100'] },
  { code: '2313', name: '華通', sector: 'tech', price: 72.5, tags: ['under100'] },
  { code: '4904', name: '遠傳', sector: 'trad', price: 89.5, tags: ['dividend', 'under100'] },

  // 生技醫療
  { code: '6446', name: '藥華藥', sector: 'bio', price: 620.0, tags: [] },
  { code: '6472', name: '保瑞', sector: 'bio', price: 760.0, tags: [] },
  { code: '1795', name: '美時', sector: 'bio', price: 285.0, tags: [] },
  { code: '4743', name: '合一', sector: 'bio', price: 112.0, tags: [] },
  { code: '4147', name: '中裕', sector: 'bio', price: 88.0, tags: ['under100'] },

  // 傳產電信
  { code: '2412', name: '中華電', sector: 'trad', price: 124.0, tags: ['leader', 'dividend'] },
  { code: '3045', name: '台灣大', sector: 'trad', price: 112.0, tags: ['dividend'] },
  { code: '1216', name: '統一', sector: 'trad', price: 82.5, tags: ['leader', 'dividend', 'under100'] },
  { code: '2912', name: '統一超', sector: 'trad', price: 268.0, tags: ['dividend'] },
  { code: '2002', name: '中鋼', sector: 'trad', price: 21.5, tags: ['leader', 'under50', 'under100'] },
  { code: '1101', name: '台泥', sector: 'trad', price: 32.8, tags: ['dividend', 'under50', 'under100'] },
  { code: '1102', name: '亞泥', sector: 'trad', price: 42.5, tags: ['dividend', 'under50', 'under100'] },
  { code: '1301', name: '台塑', sector: 'trad', price: 41.0, tags: ['under50', 'under100'] },
  { code: '1303', name: '南亞', sector: 'trad', price: 36.5, tags: ['under50', 'under100'] },
  { code: '1326', name: '台化', sector: 'trad', price: 32.0, tags: ['under50', 'under100'] },
  { code: '2207', name: '和泰車', sector: 'trad', price: 615.0, tags: ['leader'] },
  { code: '9910', name: '豐泰', sector: 'trad', price: 138.0, tags: [] },
  { code: '1476', name: '儒鴻', sector: 'trad', price: 540.0, tags: [] }
];

// 符合台股升降單位 (Tick Size) 的跳動規則
function getTwTickSize(price) {
  if (price < 10) return 0.01;
  if (price < 50) return 0.05;
  if (price < 100) return 0.1;
  if (price < 500) return 0.5;
  if (price < 1000) return 1;
  return 5;
}

function roundToTwTick(price) {
  if (price <= 0.01) return 0.01;
  const tick = getTwTickSize(price);
  const rounded = Math.round(price / tick) * tick;
  const decimals = tick < 0.1 ? 2 : tick < 1 ? 1 : 0;
  return Number(rounded.toFixed(decimals));
}
