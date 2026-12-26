# Shlepa first training run

This is the first end-to-end supervised training pipeline for the randomly initialized Shlepa-0.1 model. It is an engineering/pipeline run, not proof of broad language ability: the current reviewed Russian dataset is small and will overfit.

## 1. Build the datasets

From the repository root:

```powershell
py -3.15 -m engine.data.build_dialogues --target 1000
py -3.15 -m engine.data.build_dataset --level starter --target 1000
```

## 2. Prepare tokenizer text

```powershell
py -3.15 -m engine.data.prepare_corpus
```

The default command reads the training splits from conversations and starter datasets, deduplicates messages, and writes UTF-8 text files to `data/corpus/`. Validation records are deliberately excluded.

## 3. Train the tokenizer from our corpus

```powershell
py -3.15 -m engine.shlepa.train_tokenizer --input data/corpus --output engine/artifacts/tokenizer.json --vocab-size 8192 --min-frequency 2
```

The actual vocabulary can be smaller than 8,192 when the corpus is small. The model training command reads the actual tokenizer vocabulary size automatically.

## 4. Train Shlepa from random initialization

```powershell
py -3.15 -m engine.shlepa.train --tokenizer engine/artifacts/tokenizer.json --train data/sft/conversations/train.jsonl --train data/sft/starter/train.jsonl --validation data/sft/conversations/validation.jsonl --validation data/sft/starter/validation.jsonl --output runs/shlepa-first --steps 1000 --batch-size 2 --grad-accum 8
```

The command combines the conversation and starter training splits, while keeping both validation splits separate from training. The loss is applied only to assistant message tokens; user messages provide context but are not targets. CUDA uses FP16 autocast and gradient scaling; CPU runs in FP32. Use `--no-fp16` to disable FP16.

Checkpoints are written to `runs/shlepa-first/latest.pt` and `best.pt`. They include model and optimizer states and can be loaded by `ShlepaModel.from_checkpoint`.

## Important limitations

- 104 curated conversations are enough to test the pipeline, not to teach a useful general-purpose Russian language model.
- A low training loss on this tiny set can mean memorization. Evaluate with held-out prompts and expand the corpus before treating the model as capable.
- This is supervised next-token training from random weights, not large-scale language-model pretraining. Real pretraining requires a much larger, licensed plain-text corpus.
- Keep generated datasets, tokenizer artifacts, checkpoints, and training runs local; they are excluded from Git.
