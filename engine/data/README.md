# Shlepa Dataset Factory — first version

This module builds an auditable Russian starter SFT dataset from a small curated seed bank.

## Run from the repository root

```powershell
py -3.15 -m engine.data.build_dataset --level starter --target 1000
```

The `--target` value is a maximum, not a promise. This version only creates unique prompt variants from reviewed seed answers; it does not invent new facts or pad the dataset with duplicates.

Output (ignored/local data, not committed):

- `data/sft/starter/train.jsonl`
- `data/sft/starter/validation.jsonl`
- `data/sft/starter/report.json`

Use a custom seed file with `--seeds path/to/seeds.json`. Each item must have `id`, `category`, `prompt`, and `response` fields.

## Important limitations

- This is a pipeline foundation and smoke-test dataset, not a large language corpus.
- Prompt rephrasing does not create new knowledge.
- Automated checks detect some malformed, non-Russian, repeated, or placeholder text; they cannot establish factual correctness or conversational quality.
- Do not use the generated set as evidence that the randomly initialized model can chat. The model still needs a correct pretraining corpus, tokenizer, training loop, and evaluation.
- Expand the seed bank only with reviewed material whose license permits the intended use.
