const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  isDesktop: true,
  platform: process.platform,
  syncLatest: () => ipcRenderer.invoke('sync-latest-data'),
});
