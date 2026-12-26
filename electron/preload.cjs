const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("shlepa", {
  getStatus: () => ipcRenderer.invoke("shlepa:get-status"),
  sendMessage: (message) => ipcRenderer.invoke("shlepa:send-message", message)
});
