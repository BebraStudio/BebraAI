const { app, BrowserWindow, ipcMain } = require("electron");
const { spawn } = require("node:child_process");
const { existsSync } = require("node:fs");
const path = require("node:path");
const readline = require("node:readline");

const isDev = !app.isPackaged;

let pythonProcess = null;
let backendError = null;
let nextRequestId = 1;

const pendingRequests = new Map();

let resolveBackendReady;

const backendReady = new Promise((resolve) => {
  resolveBackendReady = resolve;
});

function startShlepaBackend() {
  const projectRoot = app.getAppPath();

  // Запускаем SFT-версию сервера Шлёпы
  const scriptPath = path.join(
    projectRoot,
    "ai_v2",
    "chat_server_sft.py"
  );

  const localPython = process.platform === "win32"
    ? path.join(projectRoot, ".venv", "Scripts", "python.exe")
    : path.join(projectRoot, ".venv", "bin", "python");

  const pythonExecutable =
    process.env.BEBRA_PYTHON ||
    (existsSync(localPython) ? localPython : "python");

  if (!existsSync(scriptPath)) {
    backendError = `Не найден Python-сервер Шлёпы: ${scriptPath}`;
    resolveBackendReady();
    return;
  }

  console.log("[ShlepaAI] Starting SFT backend...");
  console.log(`[ShlepaAI] Server: ${scriptPath}`);

  pythonProcess = spawn(
    pythonExecutable,
    ["-m", "ai_v2.chat_server_sft"],
    {
      cwd: projectRoot,
      windowsHide: true,
      stdio: ["pipe", "pipe", "pipe"]
    }
  );

  const output = readline.createInterface({
    input: pythonProcess.stdout
  });

  output.on("line", (line) => {
    let message;

    try {
      message = JSON.parse(line);
    } catch {
      console.error(
        "[ShlepaAI] Некорректный ответ Python:",
        line
      );
      return;
    }

    if (message.type === "ready") {
      console.log(
        `[ShlepaAI] Модель загружена на устройстве: ${message.device}`
      );

      resolveBackendReady();
      return;
    }

    const pending = pendingRequests.get(message.id);

    if (!pending) return;

    clearTimeout(pending.timeout);
    pendingRequests.delete(message.id);

    if (message.error) {
      pending.reject(new Error(message.error));
    } else {
      pending.resolve(message.answer);
    }
  });

  pythonProcess.stderr.on("data", (chunk) => {
    console.error(
      "[ShlepaAI]",
      chunk.toString().trim()
    );
  });

  pythonProcess.on("error", (error) => {
    backendError =
      `Не удалось запустить Python для Шлёпы: ${error.message}`;

    resolveBackendReady();
    rejectAllPending(backendError);
  });

  pythonProcess.on("close", (code) => {
    if (!backendError) {
      backendError =
        `Python-сервер Шлёпы завершился (код ${code}).`;
    }

    resolveBackendReady();
    rejectAllPending(backendError);
  });
}

function rejectAllPending(reason) {
  for (const [id, pending] of pendingRequests) {
    clearTimeout(pending.timeout);
    pending.reject(new Error(reason));
    pendingRequests.delete(id);
  }
}

async function askShlepa(messages) {
  let startupTimeout;

  try {
    await Promise.race([
      backendReady,
      new Promise((_, reject) => {
        startupTimeout = setTimeout(
          () => reject(
            new Error(
              "Шлёпа загружается слишком долго. Перезапусти приложение."
            )
          ),
          120000
        );
      })
    ]);
  } finally {
    clearTimeout(startupTimeout);
  }

  if (backendError) {
    throw new Error(backendError);
  }

  if (!pythonProcess || !pythonProcess.stdin.writable) {
    throw new Error(
      "Python-сервер Шлёпы сейчас недоступен."
    );
  }

  const id = nextRequestId++;

  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => {
      pendingRequests.delete(id);

      reject(
        new Error(
          "Шлёпа слишком долго генерирует ответ. Попробуй ещё раз."
        )
      );
    }, 120000);

    pendingRequests.set(id, {
      resolve,
      reject,
      timeout
    });

    pythonProcess.stdin.write(
      JSON.stringify({ id, messages }) + "\n",
      (error) => {
        if (!error) return;

        clearTimeout(timeout);
        pendingRequests.delete(id);
        reject(error);
      }
    );
  });
}

ipcMain.handle(
  "bebra-ai:chat",
  async (_event, messages) => {
    if (
      !Array.isArray(messages) ||
      messages.length === 0 ||
      messages.length > 40
    ) {
      throw new Error(
        "Некорректная история сообщений."
      );
    }

    const safeMessages = messages.map((message) => {
      if (
        !message ||
        !["user", "assistant"].includes(message.role) ||
        typeof message.content !== "string"
      ) {
        throw new Error(
          "Получено некорректное сообщение."
        );
      }

      return {
        role: message.role,
        content: message.content.slice(0, 12000)
      };
    });

    return askShlepa(safeMessages);
  }
);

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
    window.loadFile(
      path.join(__dirname, "..", "dist", "index.html")
    );
  }
}

app.whenReady().then(() => {
  startShlepaBackend();
  createWindow();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("before-quit", () => {
  if (pythonProcess && !pythonProcess.killed) {
    pythonProcess.kill();
  }
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});