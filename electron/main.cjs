const { app, BrowserWindow, ipcMain } = require("electron");
const path = require("node:path");

const isDev = !app.isPackaged;

function createWindow() {
  const window = new BrowserWindow({
    width: 1240,
    height: 820,
    minWidth: 900,
    minHeight: 620,
    backgroundColor: "#11151d",
    title: "Shlepa Desktop",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true
    }
  });

  if (isDev) {
    window.loadURL("http://127.0.0.1:5173");
  } else {
    window.loadFile(path.join(__dirname, "..", "dist", "index.html"));
  }
}

ipcMain.handle("shlepa:get-status", async () => ({
  connected: false,
  modelName: null,
  device: null,
  message: "Python-движок пока не подключён."
}));

ipcMain.handle("shlepa:send-message", async (_event, message) => {
  if (typeof message !== "string" || !message.trim()) {
    return { ok: false, error: "Сообщение пустое." };
  }

  return {
    ok: false,
    error: "Модель Шлёпы пока не подключена. Сейчас мы собираем основу приложения."
  };
});

app.whenReady().then(() => {
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
