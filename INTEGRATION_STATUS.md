# Integration status

This branch is an integration workspace. Do not merge it into main until the full project is present and tested.

## Inspected archives

- The UI archive contains a React/Vite renderer and Electron main/preload files.
- The AI archive contains the Python model, SFT chat server, tokenizer, and training scripts.
- The AI archive does not contain model checkpoints.
- Large pretraining corpora and processed tensors should not be committed.

## Verified interface contract

The renderer sends an array of messages shaped as:
`{ role: "user" | "assistant", content: string }`.

Electron forwards one JSON line:
`{ id, messages }`.

The Python SFT server reads JSON lines from stdin and responds with JSON lines containing the same request id and either `answer` or `error`. The message protocol is compatible.

## Changes in this branch

- Python cache, virtual environments, model weights, processed tensors, and raw pretraining corpora are ignored by Git.
- Electron backend launcher now uses the repository root in development and the Electron resources directory when packaged.
- The build configuration is intentionally not yet configured to copy `ai_v2`, because that directory has not yet been committed to this branch.

## Remaining work

1. Add the inspected UI source files.
2. Add the Python source files and tokenizer under `ai_v2/`.
3. Configure electron-builder `extraResources` after the runtime directory exists.
4. Define how users obtain Python dependencies and the SFT checkpoint.
5. Run TypeScript checks, Python import/protocol checks, and a packaged Windows build.
6. Only then open a pull request to `main`.

A release is not ready until the checkpoint, Python runtime, and dependencies are available and verified.
