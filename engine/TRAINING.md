# Shlepa training pipeline

Shlepa has two separate training stages:

1. **Causal pretraining** teaches next-token prediction on a plain-text corpus.
2. **Supervised fine-tuning (SFT)** teaches the model to respond as an assistant using reviewed conversations.

The current model is small and starts from random weights. A small corpus is useful for testing the pipeline, not for producing a capable general-purpose assistant.

## 1. Prepare a plain-text corpus

Create a local folder named `data/pretrain/` and place UTF-8 `.txt` files in it. Separate individual articles, chapters, or other documents with a blank line. Use text that you have permission to use (for example, public-domain or appropriately licensed material).

Do not put the SFT JSONL files or generated model answers into this folder as a substitute for a real language corpus. Keep the corpus varied, clean, and factually reliable. The more usable text and distinct documents, the better.

## 2. Train a tokenizer on the pretraining corpus

Use a separate tokenizer for this corpus. Do not reuse the earlier `tokenizer-corrected.json`: it was trained on the tiny starter/dialogue corpus and has only 1,621 tokens.

```powershell
py -3.15 -m engine.shlepa.train_tokenizer --input data/pretrain --output data/local/tokenizer-pretrain.json --vocab-size 8192 --min-frequency 2
```

The actual vocabulary can be smaller than 8,192 if the corpus is too small. For a useful language model, the corpus should be much larger than the current SFT examples.

## 3. Run causal pretraining

```powershell
py -3.15 -m engine.shlepa.pretrain --input data/pretrain --tokenizer data/local/tokenizer-pretrain.json --output runs/shlepa-pretrain --steps 1000 --batch-size 2 --grad-accum 8 --max-seq-len 512
```

The script splits whole documents into training and validation sets before creating token blocks. Every next token is supervised, unlike SFT where only assistant tokens are targets. CUDA uses FP16 autocast and gradient scaling; CPU runs in FP32. Use `--no-fp16` to disable FP16.

Checkpoints are written to `runs/shlepa-pretrain/latest.pt` and `best.pt`. The output directory and tokenizer are local artifacts and should not be committed to Git.

## 4. Fine-tune the pretrained model on conversations

Build the reviewed SFT datasets as before:

```powershell
py -3.15 -m engine.data.build_dialogues --target 1000
py -3.15 -m engine.data.build_dataset --level starter --target 1000
```

Then fine-tune from the pretraining checkpoint, using the **same tokenizer** and **same sequence length**:

```powershell
py -3.15 -m engine.shlepa.train --tokenizer data/local/tokenizer-pretrain.json --init-checkpoint runs/shlepa-pretrain/best.pt --train data/sft/conversations/train.jsonl --train data/sft/starter/train.jsonl --validation data/sft/conversations/validation.jsonl --validation data/sft/starter/validation.jsonl --output runs/shlepa-sft --steps 300 --batch-size 2 --grad-accum 8 --max-seq-len 512
```

The trainer checks that the checkpoint configuration matches the selected tokenizer and sequence length. Without `--init-checkpoint`, SFT starts from random weights as before.

## 5. Generate a first SFT dataset with multiple providers

The multi-provider factory can create assistant answers from the curated Russian seed bank. It supports Gemini, OpenAI-compatible APIs, and a local Ollama server. Provider keys are read from environment variables only.

See [SFT_FACTORY.md](data/SFT_FACTORY.md) for provider configuration and examples. A first small run can be started with:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_KEY"
py -3.15 -m engine.data.sft_factory --providers gemini --target 100 --output runs/sft-factory-100
```

The output contains `train.jsonl`, `validation.jsonl`, and `report.json`. Review the generated examples before training. To fine-tune, pass the two JSONL files to the existing `engine.shlepa.train` command with the same pretraining checkpoint and tokenizer. The factory splits by source seed so paraphrases of one seed cannot cross the train/validation boundary.

## Important limitations

- Pretraining quality depends on the size, diversity, cleanliness, and licensing of the text corpus. The script does not download or create a corpus for you.
- A low validation loss is not proof that the model understands questions; inspect held-out generations as well.
- This is a small experimental model, not a shortcut to the scale of commercial LLMs. Expect gradual progress and keep the original checkpoints for comparison.
- Keep generated datasets, tokenizer artifacts, checkpoints, and training runs local; they are excluded from Git.
