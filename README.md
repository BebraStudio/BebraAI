# Bebra AI

**Шлёпа Нейросеть** — desktop AI assistant project by BebraStudio.

## Current status

Version **0.1.0 Alpha**. The first desktop interface is being built. The chat currently uses a clearly marked demo response; a real language model has not been connected yet.

## Requirements

- Windows 10/11
- Node.js 20 or newer
- npm

## Development

```bash
npm install
npm run dev
```

## Checks and build

```bash
npm run typecheck
npm run build
```

The Windows installer will be created in the `release` directory.

## Roadmap

- [x] Electron + React desktop foundation
- [x] First chat interface
- [ ] Connect a language model through a secure backend
- [ ] Save chat history
- [ ] Settings and model selection
