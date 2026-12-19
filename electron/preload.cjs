const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("bebraAI", {
  appName: "Bebra AI",
  version: "0.1.0",
  chat: (messages) => ipcRenderer.invoke("bebra-ai:chat", messages)
});
