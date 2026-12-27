# Unified Shlepa data collection

The unified entry point prepares the two separate training stages:

- **Pretraining**: ordinary Russian text from direct-download corpora (Russian-Taiga and RusLTC). No MediaWiki API is used.
- **SFT**: Russian user/assistant conversations from GrandMaster-PRO-MAX, converted to Shlepa's `messages` JSONL format, checked against the local tokenizer context, deduplicated and split by source cluster.

## Run both collectors

```powershell
py -3.15 -m engine.data.collect_training_data all `
  --max-docs 5000 `
  --sft-target 10000 `
  --tokenizer data/local/tokenizer-pretrain.json `
  --max-seq-len 512 `
  --min-quality-score 45
```

## Run one stage

```powershell
py -3.15 -m engine.data.collect_training_data pretrain --max-docs 5000
py -3.15 -m engine.data.collect_training_data sft --sft-target 10000
```

Outputs remain separate:

- Pretraining documents: `data/pretrain/open_collected/`
- SFT train/validation: `runs/grandmaster-sft/train.jsonl` and `validation.jsonl`
- SFT diagnostics: `runs/grandmaster-sft/report.json`, `rejected_summary.jsonl` and `quality_review.jsonl` (accepted examples with heuristic warning flags)

The SFT importer uses a cached Arrow dataset by default rather than stopping a remote streaming reader early. This avoids the Windows socket-close warning seen with early termination. Add `--streaming` only if you explicitly prefer streaming.

Each accepted SFT conversation includes a heuristic `quality_score` and `quality_flags`. The score catches likely boilerplate, speculation, repetition and disproportionate verbosity; it is **not a factuality checker**. Inspect samples before training. Lower `--min-quality-score` to admit more examples, or raise it to be stricter.

## Train Shlepa

After preparing the datasets, fine-tune from the existing pretraining checkpoint:

```powershell
py -3.15 -m engine.shlepa.train `
  --tokenizer data/local/tokenizer-pretrain.json `
  --init-checkpoint runs/shlepa-pretrain/best.pt `
  --train runs/grandmaster-sft/train.jsonl `
  --validation runs/grandmaster-sft/validation.jsonl `
  --output runs/shlepa-sft-grandmaster `
  --steps 500 `
  --batch-size 2 `
  --grad-accum 8 `
  --max-seq-len 512
```

The SFT trainer masks user tokens and computes loss only on assistant tokens. Use the same tokenizer and context length as pretraining.
