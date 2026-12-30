const { app, BrowserWindow, ipcMain, Menu, shell } = require('electron');
const path = require('path');
const fs = require('fs');

const REMOTE_SYNC_URL = 'https://jheyu0127.github.io/tw-stock-picker/synced_data.json';

function resolveDocsPath(...segments) {
  // Packaged apps copy ../docs into app.asar/docs; dev runs directly from ../docs
  const packagedPath = path.join(__dirname, 'docs', ...segments);
  if (fs.existsSync(packagedPath)) {
    return packagedPath;
  }
  return path.join(__dirname, '..', 'docs', ...segments);
}

function createWindow() {
  const iconPath = path.join(__dirname, 'build', process.platform === 'win32' ? 'icon.ico' : 'icon.png');

  const win = new BrowserWindow({
    width: 1120,
    height: 780,
    minWidth: 420,
    minHeight: 600,
    title: '台股快記・免打字選股紀錄',
    backgroundColor: '#0b1120',
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // Load bundled static web app (works offline immediately, persists localStorage reliably)
  win.loadFile(resolveDocsPath('index.html'));

  // Open external links in the user's default system browser
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith('http://') || url.startsWith('https://')) {
      shell.openExternal(url);
      return { action: 'deny' };
    }
    return { action: 'allow' };
  });

  win.webContents.on('will-navigate', (event, url) => {
    if ((url.startsWith('http://') || url.startsWith('https://')) && !url.startsWith('file://')) {
      event.preventDefault();
      shell.openExternal(url);
    }
  });

  const template = [
    ...(process.platform === 'darwin'
      ? [
          {
            label: app.name,
            submenu: [
              { role: 'about', label: '關於台股快記' },
              { type: 'separator' },
              { role: 'hide', label: '隱藏' },
              { role: 'hideOthers', label: '隱藏其他' },
              { role: 'unhide', label: '顯示全部' },
              { type: 'separator' },
              { role: 'quit', label: '結束' },
            ],
          },
        ]
      : []),
    {
      label: '檢視',
      submenu: [
        { role: 'reload', label: '重新整理' },
        { role: 'forceReload', label: '強制重新整理' },
        { type: 'separator' },
        { role: 'resetZoom', label: '實際大小' },
        { role: 'zoomIn', label: '放大' },
        { role: 'zoomOut', label: '縮小' },
        { type: 'separator' },
        { role: 'togglefullscreen', label: '全螢幕' },
        { type: 'separator' },
        {
          label: '開啟 GitHub Pages 網頁版',
          click: () => shell.openExternal('https://jheyu0127.github.io/tw-stock-picker/'),
        },
        { type: 'separator' },
        { role: 'toggleDevTools', label: '開發者工具' },
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

ipcMain.handle('sync-latest-data', async () => {
  try {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 12000);
    const res = await fetch(`${REMOTE_SYNC_URL}?t=${Date.now()}`, {
      cache: 'no-store',
      signal: controller.signal,
    });
    clearTimeout(timeoutId);
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();
    return { ok: true, source: 'remote', data };
  } catch (err) {
    // Fallback to bundled synced_data.json if offline
    try {
      const localPath = resolveDocsPath('synced_data.json');
      const raw = fs.readFileSync(localPath, 'utf-8');
      return { ok: true, source: 'local', data: JSON.parse(raw), error: err.message };
    } catch {
      return { ok: false, error: err.message };
    }
  }
});

const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on('second-instance', () => {
    const win = BrowserWindow.getAllWindows()[0];
    if (win) {
      if (win.isMinimized()) win.restore();
      win.focus();
    }
  });

  app.whenReady().then(() => {
    createWindow();
    app.on('activate', () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        createWindow();
      }
    });
  });

  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
      app.quit();
    }
  });
}
