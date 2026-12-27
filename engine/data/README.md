# Shlepa Dataset Factory

This package builds small, auditable Russian SFT datasets from reviewed seed material.

## Starter single-turn set

```powershell
py -3.15 -m engine.data.build_dataset --level starter --target 1000
```

## Multi-turn conversation set

```powershell
py -3.15 -m engine.data.build_dialogues --target 1000
```

The current reviewed conversation bank contains 22 hand-written dialogue seeds across everyday chat, technology, programming, math, conversation skills, science, and creative prompts. The builder copies these complete dialogues; it does not multiply them into fake unique examples. Output is written locally under `data/sft/` and is not committed.

## Automatic pretraining corpus

Wikisource adapter:

```powershell
py -3.15 -m engine.data.collect_corpus --max-pages 100 --max-root-pages 25 --limit-per-query 10
```

Additional independent sources (Russian Wikipedia and Wikibooks):

```powershell
py -3.15 -m engine.data.collect_multisource --max-pages 50 --limit-per-query 8
```

Both collectors write plain-text files under `data/pretrain/collected/`.
The multi-source collector uses a separate `manifest_multisource.jsonl`.
See [CORPUS_BUILDER.md](CORPUS_BUILDER.md) and
[MULTISOURCE_CORPUS.md](MULTISOURCE_CORPUS.md) for source handling and license
review. Downloaded source texts remain local and are not committed.


## Read-only pretraining corpus audit

Inspect all `.txt` files under `data/pretrain` and write a JSON report:

```powershell
py -3.15 -m engine.data.audit_corpus
```

The audit reports suspiciously short/noisy files, Cyrillic and symbol ratios, replacement/control characters, repeated character runs, unreadable files, and normalized duplicates. It does not edit, move, or delete corpus files. See `data/pretrain/audit_report.json` for per-file details. Flags are review hints; inspect the text before excluding it from training.
