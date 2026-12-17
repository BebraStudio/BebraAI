const { app, BrowserWindow, ipcMain } = require("electron");
const path = require("node:path");

const isDev = !app.isPackaged;
const OLLAMA_URL = "http://127.0.0.1:11434/api/chat";
const MODEL_NAME = "qwen3.5:4b";

ipcMain.handle("bebra-ai:chat", async (_event, messages) => {
  if (!Array.isArray(messages) || messages.length === 0 || messages.length > 40) {
    throw new Error("Некорректная история сообщений.");
  }

  const safeMessages = messages.map((message) => {
    if (
      !message ||
      !["user", "assistant"].includes(message.role) ||
      typeof message.content !== "string"
    ) {
      throw new Error("Получено некорректное сообщение.");
    }

    return {
      role: message.role,
      content: message.content.slice(0, 12000)
    };
  });

  let response;
  try {
    response = await fetch(OLLAMA_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: AbortSignal.timeout(120000),
      body: JSON.stringify({
        model: MODEL_NAME,
        stream: false,
        messages: [
          {
            role: "system",
            content:
              "Ты — Шлёпа, дружелюбный русскоязычный ИИ-помощник приложения Bebra AI от BebraStudio. " +
              "Общайся естественно, тепло и понятно. По умолчанию отвечай на русском. " +
              "Помогай с программированием, учёбой, идеями и повседневными вопросами. " +
              "Не утверждай, что выполняешь действия на компьютере, если это не так."
          },
          ...safeMessages
        ],
        options: {
          temperature: 0.7
        }
      })
    });
  } catch (error) {
    if (error.name === "TimeoutError") {
      throw new Error("Модель слишком долго отвечает. Попробуй ещё раз.");
    }
    throw new Error("Ollama не отвечает. Запусти Ollama и проверь её работу.");
  }

  if (!response.ok) {
    const details = await response.text();
    throw new Error(`Ollama вернула ошибку (${response.status}): ${details.slice(0, 300)}`);
  }

  const data = await response.json();
  const answer = data?.message?.content;
  if (typeof answer !== "string" || !answer.trim()) {
    throw new Error("Модель вернула пустой ответ.");
  }

  return answer.trim();
});

function createWindow() {
  const window = new BrowserWindow({
    width: 1180,
    height: 780,
    minWidth: 820,
    minHeight: 600,
    backgroundColor: "#ffffff",
    title: "Bebra AI",
    autoHideMenuBar: true,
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

app.whenReady().then(() => {
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
