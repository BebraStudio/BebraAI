# Direct-download open corpus collector

The `collect_open_corpus.py` module deliberately avoids MediaWiki APIs.

## Sources

- **Universal Dependencies Russian-Taiga**: CoNLL-U files downloaded directly from the public GitHub repository. The source page identifies Russian language, blog/fiction/news/poetry/social/wiki genres, and CC BY-SA 4.0. The collector reads sentence text from `# text =` metadata and groups 100 sentences per document.
- **Russian Learner Translator Corpus (RusLTC)**: direct plain-text archive. The project describes English-Russian student translations and makes the corpus available under Creative Commons Attribution-ShareAlike. The collector imports only files whose basename starts with `RU_`, skipping metadata headers.

The collector writes to `data/pretrain/open_collected` by default, preserving the existing Wikisource and MediaWiki collection directories. It scans the parent `data/pretrain` tree for already-known text hashes to avoid adding exact duplicate documents.

## Run

```powershell
py -3.15 -m engine.data.collect_open_corpus --max-docs 5000 --min-chars 300 --timeout 30 --retries 2
```

To download only Taiga:

```powershell
py -3.15 -m engine.data.collect_open_corpus --skip-rusltc
```

To download only RusLTC:

```powershell
py -3.15 -m engine.data.collect_open_corpus --skip-taiga
```

The script records source URL, attribution, license, document hash, and character count in `manifest_open.jsonl`. CC BY-SA material carries attribution and share-alike obligations. Review the original source terms and ensure the intended training and distribution use is compatible before releasing the model or dataset. This collector does not provide legal advice.
