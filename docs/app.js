// 台股免打字選股紀錄 App 邏輯（整合 GitHub 長短線自動同步）
(function () {
  const STORAGE_KEY = 'tw_stock_picks_v1';
  const THEME_KEY = 'tw_stock_theme_v1';
  const RECENT_KEY = 'tw_stock_recent_v1';
  const RADAR_KEY = 'tw_stock_radar_v1';
  const DISMISSED_KEY = 'tw_stock_dismissed_v1';
  const SYNCED_AT_KEY = 'tw_stock_synced_at_v1';

  const SECTOR_ACCENT = {
    radar: '#ec4899',
    etf: '#f59e0b',
    semi: '#6366f1',
    ai: '#ec4899',
    finance: '#0ea5e9',
    shipping: '#14b8a6',
    power: '#eab308',
    tech: '#8b5cf6',
    bio: '#10b981',
    trad: '#64748b',
    recent: '#f43f5e'
  };

  // App State
  const state = {
    view: 'picker', // 'picker' | 'records'
    sector: 'radar',
    quickFilter: 'all',
    recordFilter: 'all',
    quickTapMode: false,
    quickTapAction: 'buy', // 'buy' | 'watch'
    records: loadJson(STORAGE_KEY, []),
    recentCodes: loadJson(RECENT_KEY, []),
    radarStocks: loadJson(RADAR_KEY, []),
    dismissedIds: new Set(loadJson(DISMISSED_KEY, [])),
    syncedAt: localStorage.getItem(SYNCED_AT_KEY) || '',
    lastDeleted: null,
    keypadInput: '',
    draft: null
  };

  // Register Service Worker for Mobile PWA offline support
  if ('serviceWorker' in navigator && location.protocol.startsWith('http')) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }

  // Helpers
  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveRecords() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.records));
    updateCounters();
  }

  function saveRecent(code) {
    state.recentCodes = [code, ...state.recentCodes.filter((c) => c !== code)].slice(0, 24);
    localStorage.setItem(RECENT_KEY, JSON.stringify(state.recentCodes));
  }

  function formatDate(dateObj) {
    const y = dateObj.getFullYear();
    const m = String(dateObj.getMonth() + 1).padStart(2, '0');
    const d = String(dateObj.getDate()).padStart(2, '0');
    return `${y}-${m}-${d}`;
  }

  function getTodayStr() {
    return formatDate(new Date());
  }

  function shiftDateStr(dateStr, days) {
    const [y, m, d] = dateStr.split('-').map(Number);
    const dt = new Date(y, m - 1, d + days);
    return formatDate(dt);
  }

  function formatMoney(num) {
    return '$' + Math.round(num).toLocaleString('zh-TW');
  }

  function formatPrice(p) {
    const tick = getTwTickSize(p);
    const dec = tick < 0.1 ? 2 : tick < 1 ? 1 : 0;
    return Number(p).toFixed(dec);
  }

  function escapeHtml(val) {
    return String(val ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function saveDismissed() {
    localStorage.setItem(DISMISSED_KEY, JSON.stringify(Array.from(state.dismissedIds).slice(-200)));
  }

  function updateSyncStatusLabel() {
    const el = document.getElementById('syncStatusSub');
    if (!el) return;
    el.textContent = state.syncedAt ? `最後同步：${state.syncedAt}` : '尚未同步雲端資料';
  }

  function getActiveHeldCodeSet() {
    // GitHub 持股（gh-*-hold-*）代表目前開倉部位；手動買賣以淨股數（買進 - 賣出 > 0）判定持有中
    const held = new Set();
    const manualNet = new Map();
    state.records.forEach((r) => {
      if (r.source === 'github' || String(r.id || '').startsWith('gh-')) {
        if (r.action === 'buy' && (r.shares || 0) > 0) held.add(r.code);
        return;
      }
      if (r.action === 'buy') {
        manualNet.set(r.code, (manualNet.get(r.code) || 0) + (Number(r.shares) || 0));
      } else if (r.action === 'sell') {
        manualNet.set(r.code, (manualNet.get(r.code) || 0) - (Number(r.shares) || 0));
      }
    });
    manualNet.forEach((netShares, code) => {
      if (netShares > 0) held.add(code);
    });
    return held;
  }

  function computeNetPortfolioAmount() {
    // GitHub 持股直接計入；手動買賣則依個股淨持倉股數 × 加權買進均價計算，避免已賣出部位灌水
    let total = 0;
    const manualPos = new Map(); // code -> { buyShares, buyCost, sellShares }
    state.records.forEach((r) => {
      const sh = Number(r.shares) || 0;
      const px = Number(r.price) || 0;
      if (r.source === 'github' || String(r.id || '').startsWith('gh-')) {
        if (r.action === 'buy' && sh > 0 && px > 0) total += sh * px;
        return;
      }
      if (r.action !== 'buy' && r.action !== 'sell') return;
      const entry = manualPos.get(r.code) || { buyShares: 0, buyCost: 0, sellShares: 0 };
      if (r.action === 'buy') {
        entry.buyShares += sh;
        entry.buyCost += sh * px;
      } else {
        entry.sellShares += sh;
      }
      manualPos.set(r.code, entry);
    });
    manualPos.forEach((p) => {
      const netSh = Math.max(0, p.buyShares - p.sellShares);
      if (netSh > 0 && p.buyShares > 0) {
        const avgBuy = p.buyCost / p.buyShares;
        total += netSh * avgBuy;
      }
    });
    return total;
  }

  let toastTimer = null;
  function showToast(msg, options = {}) {
    const el = document.getElementById('toast');
    const textEl = document.getElementById('toastText');
    const undoBtn = document.getElementById('toastUndoBtn');
    if (textEl) {
      textEl.textContent = msg;
    } else {
      el.textContent = msg;
    }
    if (undoBtn) {
      undoBtn.classList.toggle('hidden', !options.showUndo);
    }
    el.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.classList.remove('show');
      if (undoBtn) undoBtn.classList.add('hidden');
      state.lastDeleted = null;
    }, options.showUndo ? 5000 : 2600);
  }

  function vibrateLight() {
    if (navigator.vibrate) navigator.vibrate(12);
  }

  function getLatestPriceForCode(code, fallbackPrice) {
    const radar = state.radarStocks.find((s) => s.code === code);
    if (radar && radar.price > 0) return radar.price;
    const found = state.records.find((r) => r.code === code && r.price > 0);
    return found ? found.price : fallbackPrice;
  }

  function getAllKnownStocks() {
    const map = new Map();
    TW_STOCKS.forEach((s) => map.set(s.code, s));
    state.radarStocks.forEach((r) => {
      if (!map.has(r.code)) {
        map.set(r.code, {
          code: r.code,
          name: r.name,
          sector: 'radar',
          price: r.price,
          tags: r.tags || []
        });
      }
    });
    return Array.from(map.values());
  }

  // Merge synced GitHub data into local state without losing manual picks or keeping stale ghost holdings
  function mergeGitHubPayload(payload, silent = false) {
    if (!payload || !Array.isArray(payload.records)) return;

    const incomingIds = new Set(payload.records.map((item) => item.id));
    const existingMap = new Map();

    // 1. 保留所有本機手動紀錄；GitHub 來源紀錄僅保留仍存在於最新 payload 中者（徹底消除已清倉鬼影持股）
    state.records.forEach((r) => {
      const isGh = r.source === 'github' || String(r.id || '').startsWith('gh-');
      if (!isGh || incomingIds.has(r.id)) {
        existingMap.set(r.id, r);
      }
    });

    let addedCount = 0;
    payload.records.forEach((item) => {
      // 使用者主動刪除（隱藏）的 GitHub 觀察名單不再自動復活
      if (item.action === 'watch' && state.dismissedIds.has(item.id)) {
        existingMap.delete(item.id);
        return;
      }
      if (!existingMap.has(item.id)) {
        addedCount++;
      }
      // Always update GitHub-sourced entries with latest metadata/dates
      existingMap.set(item.id, item);
    });

    // Sort: newest date first, then buy > sell > watch
    const actionRank = { buy: 3, sell: 2, watch: 1 };
    state.records = Array.from(existingMap.values()).sort((a, b) => {
      if (b.date !== a.date) return (b.date || '').localeCompare(a.date || '');
      const ar = actionRank[a.action] || 0;
      const br = actionRank[b.action] || 0;
      if (br !== ar) return br - ar;
      return (b.createdAt || 0) - (a.createdAt || 0);
    });

    if (Array.isArray(payload.radarStocks)) {
      state.radarStocks = payload.radarStocks;
      localStorage.setItem(RADAR_KEY, JSON.stringify(state.radarStocks));
    }
    if (payload.syncedAt) {
      state.syncedAt = payload.syncedAt;
      localStorage.setItem(SYNCED_AT_KEY, state.syncedAt);
    }

    saveRecords();
    updateSyncStatusLabel();
    renderSectors();
    renderStocks();
    if (state.view === 'records') renderRecords();

    if (!silent) {
      const watchTotal = (payload.radarStocks || []).length;
      showToast(`🔄 已同步 GitHub：${watchTotal} 檔長短線觀察名單` + (addedCount > 0 ? `（新增 ${addedCount} 筆）` : ''));
    }
  }

  async function loadInitialSyncedData() {
    // 1. Load embedded script fallback first (works offline and on file://)
    if (window.SYNCED_GITHUB_DATA) {
      mergeGitHubPayload(window.SYNCED_GITHUB_DATA, true);
    }
    // 2. If running inside the Electron desktop app, fetch latest from GitHub Pages via IPC
    if (window.electronAPI && typeof window.electronAPI.syncLatest === 'function') {
      try {
        const res = await window.electronAPI.syncLatest();
        if (res && res.ok && res.data) {
          mergeGitHubPayload(res.data, true);
        }
      } catch {
        // Offline fallback already loaded
      }
      return;
    }
    // 3. If running via HTTP server (or Capacitor Android), fetch latest synced_data.json
    const isCapacitorNative = Boolean(
      window.Capacitor &&
      typeof window.Capacitor.isNativePlatform === 'function' &&
      window.Capacitor.isNativePlatform()
    );
    const remoteSyncUrl = 'https://jheyu0127.github.io/tw-stock-picker/synced_data.json';
    if (isCapacitorNative) {
      try {
        const res = await fetch(`${remoteSyncUrl}?t=${Date.now()}`, { cache: 'no-store' });
        if (res.ok) {
          const data = await res.json();
          mergeGitHubPayload(data, true);
        }
      } catch {
        // Offline fallback already loaded
      }
      return;
    }
    if (location.protocol.startsWith('http')) {
      try {
        const res = await fetch(`./synced_data.json?t=${Date.now()}`, { cache: 'no-store' });
        if (res.ok) {
          const data = await res.json();
          mergeGitHubPayload(data, true);
        }
      } catch {
        // Offline fallback already loaded
      }
    }
  }

  async function triggerLiveGitHubSync() {
    const icon = document.getElementById('syncIcon');
    icon.classList.add('spin');
    try {
      if (window.electronAPI && typeof window.electronAPI.syncLatest === 'function') {
        const res = await window.electronAPI.syncLatest();
        if (res && res.ok && res.data) {
          mergeGitHubPayload(res.data, false);
          if (res.source === 'local') {
            showToast('目前為離線模式，已載入內建清單');
          }
          return;
        }
      }
      const isCapacitorNative = Boolean(
        window.Capacitor &&
        typeof window.Capacitor.isNativePlatform === 'function' &&
        window.Capacitor.isNativePlatform()
      );
      if (isCapacitorNative) {
        try {
          const res = await fetch(`https://jheyu0127.github.io/tw-stock-picker/synced_data.json?t=${Date.now()}`, { cache: 'no-store' });
          if (res.ok) {
            const data = await res.json();
            mergeGitHubPayload(data, false);
            return;
          }
        } catch {}
      }
      if (location.protocol.startsWith('http')) {
        // 先嘗試本機即時同步 API（優先 POST，相容舊版伺服器）
        try {
          const apiRes = await fetch(`/api/sync?t=${Date.now()}`, { method: 'POST', cache: 'no-store' });
          if (apiRes.ok) {
            const data = await apiRes.json();
            mergeGitHubPayload(data, false);
            return;
          }
        } catch {}
        // GitHub Pages 等靜態託管直接重抓最新 synced_data.json
        const jsonRes = await fetch(`./synced_data.json?t=${Date.now()}`, { cache: 'no-store' });
        if (jsonRes.ok) {
          const data = await jsonRes.json();
          mergeGitHubPayload(data, false);
          return;
        }
      }
      if (window.SYNCED_GITHUB_DATA) {
        mergeGitHubPayload(window.SYNCED_GITHUB_DATA, false);
      } else {
        showToast('目前為離線模式，連網後可同步最新清單');
      }
    } catch {
      showToast('同步失敗，請稍後再試');
    } finally {
      icon.classList.remove('spin');
    }
  }

  // Theme
  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY) || 'light';
    document.documentElement.setAttribute('data-theme', saved);
    document.getElementById('themeToggleBtn').textContent = saved === 'dark' ? '☀️' : '🌙';
  }

  function toggleTheme() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    const next = current === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    localStorage.setItem(THEME_KEY, next);
    document.getElementById('themeToggleBtn').textContent = next === 'dark' ? '☀️' : '🌙';
  }

  // Navigation
  function setView(view) {
    state.view = view;
    document.getElementById('viewPicker').classList.toggle('hidden', view !== 'picker');
    document.getElementById('viewRecords').classList.toggle('hidden', view !== 'records');

    document.querySelectorAll('[data-view]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === view);
    });

    if (view === 'records') {
      renderRecords();
    } else {
      renderStocks();
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function updateCounters() {
    const count = state.records.length;
    const watchCount = state.records.filter((r) => r.action === 'watch').length;
    document.getElementById('desktopRecordCount').textContent = count;
    document.getElementById('mobileRecordCount').textContent = count;
    const todayPill = document.getElementById('todayCountPill');
    if (todayPill) todayPill.textContent = `觀察 ${watchCount} 檔・共 ${count} 筆`;
  }

  // Render Sectors & Filters
  function renderSectors() {
    const row = document.getElementById('sectorRow');
    row.innerHTML = TW_SECTORS.map((s) => {
      const extra = s.id === 'radar' && state.radarStocks.length > 0 ? ` (${state.radarStocks.length})` : '';
      return `
        <button class="sector-chip ${state.sector === s.id ? 'active' : ''}" data-sector="${s.id}" type="button">
          <span>${s.icon}</span><span>${s.label}${extra}</span>
        </button>
      `;
    }).join('');
  }

  function renderQuickFilters() {
    const row = document.getElementById('filterRow');
    if (state.sector === 'radar') {
      const radarFilters = [
        { id: 'all', label: '全部發送' },
        { id: 'radar_short', label: '⚡ 短線雷達' },
        { id: 'radar_long', label: '📡 長線週報' },
        { id: 'radar_both', label: '🔥 長短線共振' }
      ];
      row.innerHTML = radarFilters
        .map(
          (f) => `
        <button class="filter-chip ${state.quickFilter === f.id ? 'active' : ''}" data-qfilter="${f.id}" type="button">
          ${f.label}
        </button>
      `
        )
        .join('');
      return;
    }

    row.innerHTML = QUICK_FILTERS.map(
      (f) => `
      <button class="filter-chip ${state.quickFilter === f.id ? 'active' : ''}" data-qfilter="${f.id}" type="button">
        ${f.label}
      </button>
    `
    ).join('');
  }

  // Render Stocks Grid
  function renderStocks() {
    const grid = document.getElementById('stockGrid');
    const boughtCodeSet = getActiveHeldCodeSet();

    let list = [];

    if (state.sector === 'radar') {
      list = state.radarStocks.slice();
      if (state.quickFilter !== 'all') {
        list = list.filter((s) => (s.tags || []).includes(state.quickFilter));
      }
    } else {
      list = TW_STOCKS.slice();
      if (state.sector === 'recent') {
        const orderMap = new Map(state.recentCodes.map((c, i) => [c, i]));
        list = list
          .filter((s) => orderMap.has(s.code))
          .sort((a, b) => orderMap.get(a.code) - orderMap.get(b.code));
      } else if (state.sector !== 'all') {
        list = list.filter((s) => s.sector === state.sector);
      }

      if (state.quickFilter !== 'all') {
        list = list.filter((s) => (s.tags || []).includes(state.quickFilter));
      }
    }

    if (list.length === 0) {
      grid.innerHTML = `
        <div class="empty-state" style="grid-column: 1 / -1;">
          <div class="empty-icon">📭</div>
          <div>此分類目前沒有符合的股票</div>
          <div style="margin-top:8px; font-size:13px;">可切換其他分類，或點擊右上角「同步」拉取 GitHub 最新選股</div>
        </div>
      `;
      return;
    }

    const actionBadgeText = state.quickTapMode
      ? state.quickTapAction === 'buy'
        ? '⚡ 買1張'
        : '⚡ 觀察'
      : '+ 記錄';

    grid.innerHTML = list
      .map((s) => {
        const isHeld = boughtCodeSet.has(s.code);
        const displayPrice = getLatestPriceForCode(s.code, s.price);
        const accent = SECTOR_ACCENT[s.sector] || '#3b82f6';

        let subLabel = isHeld ? '🔴 持有中' : '參考價';
        if (s.sector === 'radar') {
          const stLabel = s.strategy === 'both' ? '長短共振' : s.strategy === 'long' ? '長線' : '短線';
          subLabel = `${stLabel}・${(s.latestDate || '').slice(5)}`;
        }

        return `
          <button class="stock-card ${isHeld ? 'picked-today' : ''}" style="--card-accent:${accent}" data-code="${escapeHtml(s.code)}" data-name="${escapeHtml(s.name)}" data-price="${Number(displayPrice) || 0}" type="button">
            <div class="stock-card-top">
              <span class="stock-code">${escapeHtml(s.code)}</span>
              <span class="stock-price">${formatPrice(displayPrice)}</span>
            </div>
            <div class="stock-name">${escapeHtml(s.name)}</div>
            <div class="stock-card-footer">
              <span>${escapeHtml(subLabel)}</span>
              <span class="quick-add-pill">${isHeld ? '加碼/賣出' : actionBadgeText}</span>
            </div>
          </button>
        `;
      })
      .join('');
  }

  // Quick-Tap Mode vs Detailed Zero-Typing Sheet
  function handleStockTap(code, name, price) {
    vibrateLight();
    if (state.quickTapMode) {
      const action = state.quickTapAction;
      const newRecord = {
        id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
        code,
        name,
        action,
        unit: 'lot',
        qty: action === 'watch' ? 0 : 1,
        shares: action === 'watch' ? 0 : 1000,
        price: roundToTwTick(price),
        date: getTodayStr(),
        reasons: [],
        confidence: 3,
        createdAt: Date.now()
      };
      state.records.unshift(newRecord);
      saveRecords();
      saveRecent(code);
      renderStocks();
      const label = action === 'buy' ? '買進 1 張' : '加入觀察';
      showToast(`⚡ 已快記：${code} ${name}（${label}）`);
      return;
    }

    openRecordModal({
      code,
      name,
      refPrice: price,
      price: roundToTwTick(price),
      action: 'buy',
      unit: 'lot',
      qty: 1,
      date: getTodayStr(),
      reasons: [],
      confidence: 3
    });
  }

  // Record Modal
  function openRecordModal(draft) {
    state.draft = { ...draft, reasons: [...(draft.reasons || [])] };
    document.getElementById('modalCode').textContent = state.draft.code;
    document.getElementById('modalName').textContent = state.draft.name;
    document.getElementById('priceRefHint').textContent = `參考價 ${formatPrice(state.draft.refPrice)}`;

    renderModalState();
    document.getElementById('recordModal').classList.add('open');
  }

  function closeRecordModal() {
    document.getElementById('recordModal').classList.remove('open');
    state.draft = null;
  }

  function renderModalState() {
    const d = state.draft;
    if (!d) return;

    document.querySelectorAll('.seg-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.action === d.action);
    });

    const isWatch = d.action === 'watch';
    document.getElementById('qtySection').classList.toggle('hidden', isWatch);

    document.getElementById('unitLotBtn').classList.toggle('active', d.unit === 'lot');
    document.getElementById('unitShareBtn').classList.toggle('active', d.unit === 'share');

    document.getElementById('qtyDisplay').textContent =
      d.unit === 'lot' ? `${d.qty} 張 (${(d.qty * 1000).toLocaleString()}股)` : `${d.qty} 股`;

    const qtyPresets = d.unit === 'lot' ? [1, 2, 3, 5, 10] : [10, 50, 100, 200, 500];
    document.getElementById('qtyQuickChips').innerHTML = qtyPresets
      .map(
        (v) => `
      <button class="q-chip ${d.qty === v ? 'active' : ''}" data-qval="${v}" type="button">
        ${v}${d.unit === 'lot' ? '張' : '股'}
      </button>
    `
      )
      .join('');

    document.getElementById('priceDisplay').textContent = formatPrice(d.price);

    document.getElementById('dateDisplay').textContent = d.date;
    const today = getTodayStr();
    const yesterday = shiftDateStr(today, -1);
    const twoDaysAgo = shiftDateStr(today, -2);
    document.querySelectorAll('[data-day-offset]').forEach((btn) => {
      const off = Number(btn.dataset.dayOffset);
      const target = off === 0 ? today : off === -1 ? yesterday : twoDaysAgo;
      btn.classList.toggle('active', d.date === target);
    });

    document.getElementById('reasonGrid').innerHTML = PICK_REASONS.map(
      (r) => `
      <button class="reason-btn ${d.reasons.includes(r.id) ? 'active' : ''}" data-reason="${r.id}" type="button">
        ${r.icon} ${r.label}
      </button>
    `
    ).join('');

    document.querySelectorAll('.star-btn').forEach((btn) => {
      btn.classList.toggle('active', Number(btn.dataset.conf) === d.confidence);
    });

    const submitBtn = document.getElementById('submitRecordBtn');
    submitBtn.className = `submit-btn ${d.action}`;
    const isEdit = Boolean(d.editingId);
    if (isWatch) {
      submitBtn.textContent = isEdit
        ? `儲存修改（觀察參考價 ${formatPrice(d.price)}）`
        : `加入觀察清單（參考價 ${formatPrice(d.price)}）`;
    } else {
      const shares = d.unit === 'lot' ? d.qty * 1000 : d.qty;
      const total = shares * d.price;
      const verb = isEdit ? '儲存修改' : d.action === 'buy' ? '確認買進' : '確認賣出';
      submitBtn.textContent = `${verb}（估算 ${formatMoney(total)}）`;
    }
  }

  function submitDraft() {
    const d = state.draft;
    if (!d) return;
    vibrateLight();
    const shares = d.action === 'watch' ? 0 : d.unit === 'lot' ? d.qty * 1000 : d.qty;
    const isEdit = Boolean(d.editingId);
    if (isEdit) {
      const idx = state.records.findIndex((r) => r.id === d.editingId);
      if (idx >= 0) {
        const old = state.records[idx];
        state.records[idx] = {
          ...old,
          action: d.action,
          unit: d.unit,
          qty: d.action === 'watch' ? 0 : d.qty,
          shares,
          price: d.price,
          date: d.date,
          reasons: d.reasons,
          confidence: d.confidence
        };
      }
    } else {
      const rec = {
        id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
        code: d.code,
        name: d.name,
        action: d.action,
        unit: d.unit,
        qty: d.action === 'watch' ? 0 : d.qty,
        shares,
        price: d.price,
        date: d.date,
        reasons: d.reasons,
        confidence: d.confidence,
        createdAt: Date.now()
      };
      state.records.unshift(rec);
    }
    saveRecords();
    saveRecent(d.code);
    closeRecordModal();
    if (state.view === 'records') {
      renderRecords();
    } else {
      renderStocks();
    }
    const actionLabel = d.action === 'buy' ? '買進' : d.action === 'sell' ? '賣出' : '觀察';
    showToast(isEdit ? `✏️ 已更新：${d.code} ${d.name}（${actionLabel}）` : `✅ 已記錄：${d.code} ${d.name}（${actionLabel}）`);
  }

  // Render Records View
  function renderRecords() {
    const listEl = document.getElementById('pickList');
    const all = state.records;

    const buyList = all.filter((r) => r.action === 'buy');
    const watchList = all.filter((r) => r.action === 'watch');
    const totalBuyAmt = computeNetPortfolioAmount();

    document.getElementById('statTotal').textContent = all.length;
    document.getElementById('statBuy').textContent = buyList.length;
    document.getElementById('statWatch').textContent = watchList.length;
    document.getElementById('statAmount').textContent = formatMoney(totalBuyAmt);

    let filtered = all;
    if (['buy', 'sell', 'watch'].includes(state.recordFilter)) {
      filtered = all.filter((r) => r.action === state.recordFilter);
    } else if (state.recordFilter === 'long') {
      filtered = all.filter((r) => r.strategy === 'long' || r.strategy === 'both');
    } else if (state.recordFilter === 'short') {
      filtered = all.filter((r) => r.strategy === 'short' || r.strategy === 'both');
    }

    if (filtered.length === 0) {
      listEl.innerHTML = `
        <div class="empty-state">
          <div class="empty-icon">📈</div>
          <div style="font-weight:700; color:var(--text);">此篩選目前沒有紀錄</div>
          <div style="margin-top:6px; font-size:13px;">可切換其他篩選，或點右上角「同步」拉取 GitHub 紀錄</div>
        </div>
      `;
      return;
    }

    const reasonMap = new Map(PICK_REASONS.map((r) => [r.id, `${r.icon} ${r.label}`]));

    listEl.innerHTML = filtered
      .map((r) => {
        const actionText = r.action === 'buy' ? '買進' : r.action === 'sell' ? '已清倉' : '觀察中';
        const qtyText =
          r.action === 'watch'
            ? '觀察追蹤'
            : r.unit === 'lot'
            ? `${r.qty} 張`
            : `${r.qty} 股`;

        let totalHtml = r.action === 'watch' ? `參考 ${formatPrice(r.price)}` : formatMoney(r.shares * r.price);
        if (r.action === 'sell' && typeof r.pnl === 'number') {
          const cls = r.pnl >= 0 ? 'pnl-pos' : 'pnl-neg';
          const sign = r.pnl >= 0 ? '+' : '';
          totalHtml = `<span class="${cls}">${sign}${Math.round(r.pnl).toLocaleString()} 元</span>`;
        }

        const unitText =
          r.action === 'watch'
            ? ''
            : r.action === 'sell' && typeof r.retPct === 'number'
            ? `${qtyText} (${r.retPct >= 0 ? '+' : ''}${r.retPct}%)`
            : `${qtyText} × ${formatPrice(r.price)}`;
        const stars = '★'.repeat(r.confidence || 3);

        const stratBadge =
          r.strategy === 'both'
            ? `<span class="strat-tag both">長短共振</span>`
            : r.strategy === 'long'
            ? `<span class="strat-tag long">長線</span>`
            : r.strategy === 'short'
            ? `<span class="strat-tag short">短線</span>`
            : '';

        const reasonsHtml = (r.reasons || [])
          .map((id) => `<span class="reason-pill">${escapeHtml(reasonMap.get(id) || id)}</span>`)
          .join('');

        const metaBox = r.meta ? `<div class="pick-note-box">${escapeHtml(r.meta)}</div>` : '';
        const safeId = escapeHtml(r.id);
        const safeAction = ['buy', 'sell', 'watch'].includes(r.action) ? r.action : 'watch';
        const isManual = !(r.source === 'github' || String(r.id || '').startsWith('gh-'));

        const followUpBtn =
          safeAction === 'watch'
            ? `<button class="mini-btn buy" data-convert-buy="${safeId}" type="button">實際買進</button>`
            : safeAction === 'buy'
            ? `<button class="mini-btn sell" data-convert-sell="${safeId}" type="button">記錄賣出</button>`
            : '';

        const editBtn = isManual
          ? `<button class="mini-btn edit" data-edit-id="${safeId}" type="button">編輯</button>`
          : '';

        return `
          <article class="pick-item ${safeAction}">
            <div class="pick-header">
              <div>
                <div class="pick-title-row">
                  <span class="action-tag ${safeAction}">${actionText}</span>
                  ${stratBadge}
                  <span class="stock-code">${escapeHtml(r.code)}</span>
                  <span class="pick-stock-name">${escapeHtml(r.name)}</span>
                </div>
                <div class="pick-meta" style="margin-top:5px;">
                  📅 ${escapeHtml(r.date)} ・ 信心 ${stars}
                </div>
              </div>
              <div class="pick-amount">
                <div class="pick-total">${totalHtml}</div>
                <div class="pick-unit">${escapeHtml(unitText)}</div>
              </div>
            </div>
            ${metaBox}
            ${reasonsHtml ? `<div class="pick-reasons">${reasonsHtml}</div>` : ''}
            <div class="pick-footer">
              <span class="pick-meta">${safeAction === 'watch' ? 'GitHub 自動追蹤觀察' : `共 ${(Number(r.shares) || 0).toLocaleString()} 股`}</span>
              <div class="pick-item-actions">
                ${editBtn}
                ${followUpBtn}
                <button class="mini-btn danger" data-delete-id="${safeId}" type="button">${!isManual && safeAction === 'watch' ? '隱藏' : '刪除'}</button>
              </div>
            </div>
          </article>
        `;
      })
      .join('');
  }

  // Numeric Tap Keypad
  function openKeypadModal() {
    state.keypadInput = '';
    renderKeypad();
    document.getElementById('keypadModal').classList.add('open');
  }

  function closeKeypadModal() {
    document.getElementById('keypadModal').classList.remove('open');
  }

  function renderKeypad() {
    const digitsEl = document.getElementById('keypadDigits');
    const matchesEl = document.getElementById('keypadMatches');
    const val = state.keypadInput;

    if (!val) {
      digitsEl.innerHTML = `<span class="keypad-placeholder">點擊下方數字找台股代號</span>`;
      matchesEl.innerHTML = '';
      return;
    }

    digitsEl.textContent = val;
    const catalog = getAllKnownStocks();
    const matches = catalog.filter((s) => s.code.startsWith(val)).slice(0, 6);

    let html = matches
      .map(
        (s) => `
      <button class="match-row" data-kcode="${escapeHtml(s.code)}" data-kname="${escapeHtml(s.name)}" data-kprice="${Number(s.price) || 0}" type="button">
        <span><span class="stock-code">${escapeHtml(s.code)}</span> ${escapeHtml(s.name)}</span>
        <span>${formatPrice(s.price)} ➔</span>
      </button>
    `
      )
      .join('');

    const exactExists = catalog.some((s) => s.code === val);
    if (val.length >= 4 && !exactExists) {
      const safeVal = escapeHtml(val);
      html += `
        <button class="match-row" data-kcode="${safeVal}" data-kname="自選股 ${safeVal}" data-kprice="50" type="button">
          <span>➕ 直接記錄代號 <strong>${safeVal}</strong></span>
          <span>去記錄 ➔</span>
        </button>
      `;
    }

    matchesEl.innerHTML = html || `<div class="pick-meta" style="padding:8px 4px;">繼續點選數字（滿4碼可直接記錄任意代號）</div>`;
  }

  // Export CSV (UTF-8 BOM for Excel)
  function exportCsv() {
    if (state.records.length === 0) {
      showToast('目前沒有紀錄可以匯出');
      return;
    }
    const reasonMap = new Map(PICK_REASONS.map((r) => [r.id, r.label]));
    const header = ['日期', '動作', '策略', '代號', '名稱', '單位', '數量', '總股數', '價格', '估算金額', '信心指數', '選股理由', '備註'];
    const rows = state.records.map((r) => {
      const actionText = r.action === 'buy' ? '買進' : r.action === 'sell' ? '賣出' : '觀察';
      const stratText = r.strategy === 'both' ? '長短共振' : r.strategy === 'long' ? '長線' : r.strategy === 'short' ? '短線' : '自選';
      const unitText = r.action === 'watch' ? '-' : r.unit === 'lot' ? '張' : '股';
      const total = r.action === 'watch' ? 0 : Math.round(r.shares * r.price);
      const reasons = (r.reasons || []).map((id) => reasonMap.get(id) || id).join(' / ');
      return [r.date, actionText, stratText, `="${r.code}"`, r.name, unitText, r.qty, r.shares, r.price, total, r.confidence, reasons, r.meta || '']
        .map((v) => `"${String(v).replace(/"/g, '""')}"`)
        .join(',');
    });
    const csv = '\uFEFF' + [header.join(','), ...rows].join('\r\n');
    downloadFile(csv, `台股選股紀錄_${getTodayStr()}.csv`, 'text/csv;charset=utf-8;');
    showToast('📥 已匯出 CSV（Excel 可直接開啟）');
  }

  function exportJson() {
    const json = JSON.stringify(state.records, null, 2);
    downloadFile(json, `tw_stock_picks_backup_${getTodayStr()}.json`, 'application/json');
    showToast('💾 已下載 JSON 備份檔');
  }

  function downloadFile(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function copySummary() {
    if (state.records.length === 0) {
      showToast('目前沒有紀錄可以複製');
      return;
    }
    const reasonMap = new Map(PICK_REASONS.map((r) => [r.id, r.label]));
    const lines = [`📊 台股實際選股與觀察名單（共 ${state.records.length} 筆）`];
    state.records.slice(0, 40).forEach((r) => {
      const tag = r.action === 'buy' ? '🔴買進' : r.action === 'sell' ? '🟢清倉' : '🔵觀察';
      const qty = r.action === 'watch' ? '' : r.unit === 'lot' ? ` ${r.qty}張` : ` ${r.qty}股`;
      const reasons = (r.reasons || []).map((id) => `#${reasonMap.get(id) || id}`).join(' ');
      lines.push(`${r.date} ${tag} ${r.code} ${r.name}${qty} @${formatPrice(r.price)} ${reasons}`.trim());
    });
    navigator.clipboard.writeText(lines.join('\n')).then(
      () => showToast('📋 已複製選股摘要，可直接貼到 Line / Notion'),
      () => showToast('複製失敗，請改用匯出 CSV')
    );
  }

  // Event Wiring
  function bindEvents() {
    document.getElementById('themeToggleBtn').addEventListener('click', toggleTheme);
    document.getElementById('syncGithubBtn').addEventListener('click', triggerLiveGitHubSync);

    // Mobile Guide Modal
    const guideModal = document.getElementById('mobileGuideModal');
    document.getElementById('openMobileGuideBtn').addEventListener('click', () => guideModal.classList.add('open'));
    document.getElementById('closeMobileGuideModal').addEventListener('click', () => guideModal.classList.remove('open'));
    document.getElementById('closeMobileGuideBtn').addEventListener('click', () => guideModal.classList.remove('open'));
    guideModal.addEventListener('click', (e) => {
      if (e.target.id === 'mobileGuideModal') guideModal.classList.remove('open');
    });

    // View Switching
    document.querySelectorAll('[data-view]').forEach((btn) => {
      btn.addEventListener('click', () => setView(btn.dataset.view));
    });

    // Quick-Tap Mode Toggle
    const quickTapToggle = document.getElementById('quickTapToggle');
    const quickTapActionBtn = document.getElementById('quickTapActionBtn');
    const modeHintText = document.getElementById('modeHintText');

    quickTapToggle.addEventListener('click', () => {
      vibrateLight();
      state.quickTapMode = !state.quickTapMode;
      quickTapToggle.classList.toggle('on', state.quickTapMode);
      quickTapToggle.textContent = state.quickTapMode ? '⚡ 一鍵快記：開' : '⚡ 一鍵快記：關';
      quickTapActionBtn.classList.toggle('hidden', !state.quickTapMode);
      modeHintText.textContent = state.quickTapMode
        ? '極速模式開啟中：點一下卡片立即寫入紀錄'
        : '點一下卡片，免打字完成選股記錄';
      renderStocks();
    });

    quickTapActionBtn.addEventListener('click', () => {
      state.quickTapAction = state.quickTapAction === 'buy' ? 'watch' : 'buy';
      quickTapActionBtn.textContent =
        state.quickTapAction === 'buy' ? '快記動作：買進1張' : '快記動作：加入觀察';
      renderStocks();
    });

    // Sector & Filter Clicks
    document.getElementById('sectorRow').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-sector]');
      if (!btn) return;
      state.sector = btn.dataset.sector;
      state.quickFilter = 'all';
      renderSectors();
      renderQuickFilters();
      renderStocks();
    });

    document.getElementById('filterRow').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-qfilter]');
      if (!btn) return;
      state.quickFilter = btn.dataset.qfilter;
      renderQuickFilters();
      renderStocks();
    });

    // Stock Grid Click
    document.getElementById('stockGrid').addEventListener('click', (e) => {
      const card = e.target.closest('.stock-card');
      if (!card) return;
      handleStockTap(card.dataset.code, card.dataset.name, Number(card.dataset.price));
    });

    // Record Modal Events
    document.getElementById('closeRecordModal').addEventListener('click', closeRecordModal);
    document.getElementById('recordModal').addEventListener('click', (e) => {
      if (e.target.id === 'recordModal') closeRecordModal();
    });

    document.querySelector('.action-segment').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-action]');
      if (!btn || !state.draft) return;
      state.draft.action = btn.dataset.action;
      renderModalState();
    });

    document.getElementById('unitLotBtn').addEventListener('click', () => {
      if (!state.draft) return;
      state.draft.unit = 'lot';
      state.draft.qty = 1;
      renderModalState();
    });

    document.getElementById('unitShareBtn').addEventListener('click', () => {
      if (!state.draft) return;
      state.draft.unit = 'share';
      state.draft.qty = 100;
      renderModalState();
    });

    document.getElementById('qtyMinusBtn').addEventListener('click', () => {
      if (!state.draft) return;
      const step = state.draft.unit === 'lot' ? 1 : 10;
      state.draft.qty = Math.max(step, state.draft.qty - step);
      renderModalState();
    });

    document.getElementById('qtyPlusBtn').addEventListener('click', () => {
      if (!state.draft) return;
      const step = state.draft.unit === 'lot' ? 1 : 10;
      state.draft.qty += step;
      renderModalState();
    });

    document.getElementById('qtyQuickChips').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-qval]');
      if (!btn || !state.draft) return;
      state.draft.qty = Number(btn.dataset.qval);
      renderModalState();
    });

    document.getElementById('priceMinusBtn').addEventListener('click', () => {
      if (!state.draft) return;
      const tick = getTwTickSize(state.draft.price - 0.001);
      state.draft.price = roundToTwTick(Math.max(0.01, state.draft.price - tick));
      renderModalState();
    });

    document.getElementById('pricePlusBtn').addEventListener('click', () => {
      if (!state.draft) return;
      const tick = getTwTickSize(state.draft.price);
      state.draft.price = roundToTwTick(state.draft.price + tick);
      renderModalState();
    });

    document.getElementById('priceQuickChips').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-pct]');
      if (!btn || !state.draft) return;
      const pct = Number(btn.dataset.pct);
      state.draft.price = roundToTwTick(state.draft.refPrice * (1 + pct / 100));
      renderModalState();
    });

    document.querySelectorAll('[data-day-offset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (!state.draft) return;
        state.draft.date = shiftDateStr(getTodayStr(), Number(btn.dataset.dayOffset));
        renderModalState();
      });
    });

    document.getElementById('datePrevBtn').addEventListener('click', () => {
      if (!state.draft) return;
      state.draft.date = shiftDateStr(state.draft.date, -1);
      renderModalState();
    });

    document.getElementById('dateNextBtn').addEventListener('click', () => {
      if (!state.draft) return;
      state.draft.date = shiftDateStr(state.draft.date, 1);
      renderModalState();
    });

    document.getElementById('reasonGrid').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-reason]');
      if (!btn || !state.draft) return;
      const id = btn.dataset.reason;
      const idx = state.draft.reasons.indexOf(id);
      if (idx >= 0) state.draft.reasons.splice(idx, 1);
      else state.draft.reasons.push(id);
      renderModalState();
    });

    document.getElementById('confidenceRow').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-conf]');
      if (!btn || !state.draft) return;
      state.draft.confidence = Number(btn.dataset.conf);
      renderModalState();
    });

    document.getElementById('submitRecordBtn').addEventListener('click', submitDraft);

    // Keypad Modal Events
    document.getElementById('openKeypadBtn').addEventListener('click', openKeypadModal);
    document.getElementById('openKeypadHeaderBtn').addEventListener('click', openKeypadModal);
    document.getElementById('navKeypadBtn').addEventListener('click', openKeypadModal);
    document.getElementById('closeKeypadModal').addEventListener('click', closeKeypadModal);
    document.getElementById('keypadModal').addEventListener('click', (e) => {
      if (e.target.id === 'keypadModal') closeKeypadModal();
    });

    document.getElementById('keypadClearBtn').addEventListener('click', () => {
      state.keypadInput = '';
      renderKeypad();
    });

    document.getElementById('keypadGrid').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-key]');
      if (!btn) return;
      vibrateLight();
      const key = btn.dataset.key;
      if (key === 'back') {
        state.keypadInput = state.keypadInput.slice(0, -1);
      } else if (state.keypadInput.length < 6) {
        state.keypadInput = (state.keypadInput + key).slice(0, 6);
      }
      renderKeypad();
    });

    document.getElementById('keypadMatches').addEventListener('click', (e) => {
      const row = e.target.closest('[data-kcode]');
      if (!row) return;
      const code = row.dataset.kcode;
      const name = row.dataset.kname;
      const price = getLatestPriceForCode(code, Number(row.dataset.kprice));
      closeKeypadModal();
      handleStockTap(code, name, price);
    });

    // Records View Events
    document.getElementById('recordFilterRow').addEventListener('click', (e) => {
      const btn = e.target.closest('[data-rfilter]');
      if (!btn) return;
      state.recordFilter = btn.dataset.rfilter;
      document.querySelectorAll('[data-rfilter]').forEach((b) => {
        b.classList.toggle('active', b.dataset.rfilter === state.recordFilter);
      });
      renderRecords();
    });

    document.getElementById('pickList').addEventListener('click', (e) => {
      const delBtn = e.target.closest('[data-delete-id]');
      if (delBtn) {
        const id = delBtn.dataset.deleteId;
        const idx = state.records.findIndex((r) => r.id === id);
        if (idx < 0) return;
        const [removed] = state.records.splice(idx, 1);
        const isGhWatch = (removed.source === 'github' || String(removed.id || '').startsWith('gh-')) && removed.action === 'watch';
        if (isGhWatch) {
          state.dismissedIds.add(removed.id);
          saveDismissed();
        }
        state.lastDeleted = { record: removed, index: idx, wasDismissed: isGhWatch };
        saveRecords();
        renderRecords();
        renderStocks();
        showToast(isGhWatch ? '🙈 已隱藏該筆觀察名單' : '🗑️ 已刪除該筆紀錄', { showUndo: true });
        return;
      }

      const editBtn = e.target.closest('[data-edit-id]');
      if (editBtn) {
        const rec = state.records.find((r) => r.id === editBtn.dataset.editId);
        if (!rec) return;
        openRecordModal({
          editingId: rec.id,
          code: rec.code,
          name: rec.name,
          refPrice: rec.price,
          price: rec.price,
          action: rec.action || 'buy',
          unit: rec.unit || 'share',
          qty: rec.action === 'watch' ? 1 : rec.qty || rec.shares || 1,
          date: rec.date || getTodayStr(),
          reasons: rec.reasons || [],
          confidence: rec.confidence || 3
        });
        return;
      }

      const buyBtn = e.target.closest('[data-convert-buy]');
      if (buyBtn) {
        const rec = state.records.find((r) => r.id === buyBtn.dataset.convertBuy);
        if (!rec) return;
        openRecordModal({
          code: rec.code,
          name: rec.name,
          refPrice: rec.price,
          price: rec.price,
          action: 'buy',
          unit: 'share',
          qty: 100,
          date: getTodayStr(),
          reasons: rec.reasons || [],
          confidence: rec.confidence || 3
        });
        return;
      }

      const sellBtn = e.target.closest('[data-convert-sell]');
      if (sellBtn) {
        const rec = state.records.find((r) => r.id === sellBtn.dataset.convertSell);
        if (!rec) return;
        openRecordModal({
          code: rec.code,
          name: rec.name,
          refPrice: rec.price,
          price: rec.price,
          action: 'sell',
          unit: rec.unit || 'share',
          qty: rec.qty || rec.shares || 100,
          date: getTodayStr(),
          reasons: [],
          confidence: rec.confidence || 3
        });
      }
    });

    // Toast Undo Delete
    const undoBtn = document.getElementById('toastUndoBtn');
    if (undoBtn) {
      undoBtn.addEventListener('click', () => {
        if (!state.lastDeleted) return;
        const { record, index, wasDismissed } = state.lastDeleted;
        state.lastDeleted = null;
        if (wasDismissed) {
          state.dismissedIds.delete(record.id);
          saveDismissed();
        }
        state.records.splice(Math.min(index, state.records.length), 0, record);
        saveRecords();
        renderRecords();
        renderStocks();
        showToast('↩️ 已復原該筆紀錄');
      });
    }

    // Keyboard Escape closes open modals
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      if (document.getElementById('recordModal').classList.contains('open')) closeRecordModal();
      if (document.getElementById('keypadModal').classList.contains('open')) closeKeypadModal();
      if (guideModal.classList.contains('open')) guideModal.classList.remove('open');
    });

    // Export / Import
    document.getElementById('exportCsvBtn').addEventListener('click', exportCsv);
    document.getElementById('exportJsonBtn').addEventListener('click', exportJson);
    document.getElementById('copySummaryBtn').addEventListener('click', copySummary);

    const importFileInput = document.getElementById('importFileInput');
    document.getElementById('importJsonBtn').addEventListener('click', () => {
      importFileInput.click();
    });
    importFileInput.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(reader.result);
          if (!Array.isArray(parsed)) throw new Error('invalid');
          const validActions = new Set(['buy', 'sell', 'watch']);
          const sanitized = parsed
            .filter((item) => item && typeof item === 'object' && item.code && validActions.has(item.action))
            .map((item) => ({
              id: String(item.id || Date.now().toString(36) + Math.random().toString(36).slice(2, 6)),
              source: item.source === 'github' ? 'github' : undefined,
              strategy: ['long', 'short', 'both'].includes(item.strategy) ? item.strategy : undefined,
              code: String(item.code).trim().slice(0, 12),
              name: String(item.name || item.code).trim().slice(0, 40),
              action: item.action,
              unit: item.unit === 'lot' ? 'lot' : 'share',
              qty: Math.max(0, Number(item.qty) || 0),
              shares: Math.max(0, Number(item.shares) || 0),
              price: Math.max(0, Number(item.price) || 0),
              date: /^\d{4}-\d{2}-\d{2}$/.test(String(item.date || '')) ? String(item.date) : getTodayStr(),
              reasons: Array.isArray(item.reasons) ? item.reasons.map((x) => String(x).slice(0, 32)).slice(0, 12) : [],
              confidence: Math.min(5, Math.max(1, Number(item.confidence) || 3)),
              meta: item.meta ? String(item.meta).slice(0, 240) : undefined,
              pnl: typeof item.pnl === 'number' && Number.isFinite(item.pnl) ? item.pnl : undefined,
              retPct: typeof item.retPct === 'number' && Number.isFinite(item.retPct) ? item.retPct : undefined,
              createdAt: Number(item.createdAt) || Date.now()
            }));
          if (sanitized.length === 0) throw new Error('empty');
          const existingMap = new Map(state.records.map((r) => [r.id, r]));
          sanitized.forEach((r) => existingMap.set(r.id, r));
          state.records = Array.from(existingMap.values());
          saveRecords();
          renderRecords();
          renderStocks();
          showToast(`📂 已安全合併還原 ${sanitized.length} 筆紀錄`);
        } catch {
          showToast('❌ 備份檔格式不正確或無有效紀錄');
        }
      };
      reader.readAsText(file);
      importFileInput.value = '';
    });
  }

  // Init
  initTheme();
  updateSyncStatusLabel();
  loadInitialSyncedData().then(() => {
    if (state.radarStocks.length === 0) state.sector = 'all';
    updateSyncStatusLabel();
    renderSectors();
    renderQuickFilters();
    renderStocks();
    updateCounters();
  });
  bindEvents();
})();
