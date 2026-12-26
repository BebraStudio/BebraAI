# Corpus Builder

Collects Russian-language source texts from Russian Wikisource into a local
plain-text corpus for Shlepa pretraining.

## Run

From the repository root:

```powershell
py -3.15 -m engine.data.collect_corpus
```

By default, the collector searches several broad subject areas and writes
individual UTF-8 documents plus `manifest.jsonl` to
`data/pretrain/collected/`.

Limit a first run:

```powershell
py -3.15 -m engine.data.collect_corpus --max-pages 20 --limit-per-query 5
```

Add focused searches:

```powershell
py -3.15 -m engine.data.collect_corpus --query "математика" --query "астрономия" --max-pages 50
```

## Safeguards and limitations

- Uses the public MediaWiki API with a descriptive User-Agent and a delay
  between requests; do not lower the delay below 0.2 seconds.
- Searches only the main namespace, keeps sufficiently long Russian text,
  removes exact normalized duplicates, and records source URLs.
- Re-running the collector preserves the manifest and avoids downloading
  page IDs already recorded.
- The collector does not independently establish the copyright status of
  every work. Wikisource hosts public-domain and freely licensed material;
  check each source page's rights notice. Preserve attribution and comply
  with the applicable license, including CC BY-SA share-alike requirements.
- This is a source collector, not a fact-checker. Review content quality,
  remove OCR errors and unsuitable pages, and keep a record of exclusions.
- Downloaded texts are local training data and are not committed to Git.

The pretraining input can include both your hand-written files and collected
documents:

```powershell
py -3.15 -m engine.shlepa.train_tokenizer --input data/pretrain --output data/local/tokenizer-pretrain.json --vocab-size 8192 --min-frequency 2
```
