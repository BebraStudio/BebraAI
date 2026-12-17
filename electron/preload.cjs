const { contextBridge } = require("electron");

contextBridge.exposeInMainWorld("bebraAI", {
  appName: "Bebra AI",
  version: "0.1.0"
});
