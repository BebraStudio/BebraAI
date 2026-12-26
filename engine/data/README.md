# Shlepa Dataset Factory

This package builds small, auditable Russian SFT datasets from reviewed seed material.

## Starter single-turn set

\`\`\`powershell
py -3.15 -m engine.data.build_dataset --level starter --target 1000
\`\`\`

## Multi-turn conversation set

\`\`\`powershell
py -3.15 -m engine.data.build_dialogues --target 1000
\`\`\`

The current reviewed conversation bank contains 22 hand-written dialogue seeds across everyday chat, technology, programming, math, conversation skills, science, and creative prompts. The builder copies these complete dialogues; it does not multiply them into fake unique examples. Output is written locally under \`data/sft/\` and is not committed.

## What the factory guarantees

- UTF-8 JSONL with alternating user/assistant messages.
- Conservative Russian-language and malformed-text checks.
- Exact duplicate removal.
- Deterministic output for a fixed seed.
- Train/validation split by source seed to avoid dialogue leakage.
- A report with counts and known limitations.

## What it does not guarantee

The factory does not create new knowledge from nothing, independently verify facts, or manufacture thousands of unique conversations. The current dialogue bank is deliberately small and hand-reviewed. Grow it with licensed, reviewed source material. Do not treat synthetic paraphrases as new factual knowledge.

## Automatic pretraining corpus

\`\`\`powershell
py -3.15 -m engine.data.collect_corpus --max-pages 100 --limit-per-query 10
\`\`\`

See [CORPUS_BUILDER.md](CORPUS_BUILDER.md) for subpage collection, source attribution,
and license-review requirements. Downloaded source texts remain local and are not committed.
