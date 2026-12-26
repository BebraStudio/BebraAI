# Shlepa Engine

Python/PyTorch engine for BebraAI.

## First model: Shlepa-0.1

- Decoder-only Transformer: 6 layers, width 512, 8 attention heads.
- Target vocabulary: 8,192 tokens. Context: 512 tokens.
- RMSNorm, RoPE, SwiGLU, tied token embeddings.
- FP32 by default for CPU tests. FP16 can be used on supported CUDA hardware.

The model starts with random weights. A successful forward pass does not mean it can chat.

## Setup

From the repository root, create a virtual environment and install engine/requirements.txt. Install a PyTorch build compatible with your Python version and CUDA setup separately if pip cannot resolve one. The requirements intentionally do not force a CUDA-specific PyTorch wheel.

## Tests

Run: python -m pytest engine/tests -q

Run a model smoke test: python -m engine.shlepa.model

## Tokenizer

Put UTF-8 .txt files in a corpus folder and run:
python -m engine.shlepa.train_tokenizer --input data/corpus --output engine/artifacts/tokenizer.json

The BPE tokenizer is trained on your own text. No pretrained model or tokenizer is used.

## Dataset factory

The first Russian starter SFT dataset builder lives in `engine/data/`.

Run from the repository root:

```powershell
py -3.15 -m engine.data.build_dataset --level starter --target 1000
```

See `engine/data/README.md` for the output format, limitations, and custom seed format. Generated datasets are local and ignored by Git.
