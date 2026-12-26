/// <reference types="vite/client" />

interface ShlepaStatus {
  connected: boolean;
  modelName: string | null;
  device: string | null;
  message: string;
}

interface ShlepaReply {
  ok: boolean;
  error?: string;
  text?: string;
}

interface Window {
  shlepa: {
    getStatus: () => Promise<ShlepaStatus>;
    sendMessage: (message: string) => Promise<ShlepaReply>;
  };
}
