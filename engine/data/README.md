# Shlepa Dataset Factory

Builds a small, auditable Russian starter SFT set from curated single-turn examples and hand-authored multi-turn conversations.

## Run from the repository root

```powershell
py -3.15 -m engine.data.build_dataset --level starter --target 1000
```

Optional paths:

```powershell
py -3.15 -m engine.data.build_dataset --seeds engine/data/starter_seeds.json --dialogues engine/data/starter_dialogues.json --output data/sft/starter --target 1000
```

The target is a maximum, not a promise. The builder does not invent extra records to hit a requested number.

## Inputs

- `starter_seeds.json`: reviewed single-turn question/answer seeds.
- `starter_dialogues.json`: complete alternating user/assistant conversations (2–12 messages).

## Outputs

- `data/sft/starter/train.jsonl`
- `data/sft/starter/validation.jsonl`
- `data/sft/starter/report.json`

The split is grouped by source ID, so prompt variants from one seed or dialogue cannot leak into both train and validation.

## Tests

```powershell
py -3.15 -m pytest engine/tests/test_dataset_factory.py -q
```

## Limitations

This is a starter SFT data pipeline, not a large Russian pretraining corpus. Rephrasing a question does not create new knowledge. Multi-turn examples are curated scenarios, not automatically fact-checked internet content. Automated checks catch malformed roles, likely non-Russian text, placeholders and some duplicates; they cannot prove truth or conversational quality. Review examples before serious training.
