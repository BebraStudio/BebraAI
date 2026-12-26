# Corpus Builder

Collects Russian-language works from Russian Wikisource into a local plain-text
corpus for Shlepa pretraining.

## Run

From the repository root:

\`\`\`powershell
py -3.15 -m engine.data.collect_corpus --max-pages 100 --max-root-pages 25 --limit-per-query 10
\`\`\`

The collector searches educational and reference topics, fetches each result,
then retrieves its rendered page text with MediaWiki `action=parse` (rather than
relying on the TextExtracts extension, which can return empty extracts on
Wikisource). It inspects search-result roots for their chapter links, but by
default downloads at most 25 new root-page texts per run and reserves the rest
of `--max-pages` for their chapters. Existing manifest pages are not downloaded
again. It follows links that are true subpages of that work (for example
\`Название книги/Глава 1\`). It deliberately does not follow arbitrary outgoing
links, which could lead into unrelated works.

Files are saved as UTF-8 under \`data/pretrain/collected/\`, with one text file
per page and a \`manifest.jsonl\` containing the source URL, title, page ID,
content hash, character count, and parent work where applicable.

## Safeguards and limitations

- Uses the public MediaWiki API with POST form requests (so long title lists
  do not cause HTTP 414), a descriptive User-Agent, and a delay of at least
  0.2 seconds.
- Retries temporary API overload, rate-limit, server, and network failures
  up to three attempts, with a maximum eight-second wait between attempts.
  If a search topic remains unavailable, it logs a warning and continues.
  If an individual page's rendered text cannot be fetched, it records the
  failure and skips that page instead of aborting the entire run.
- `--max-pages` is the maximum number of page texts to fetch in one run. `--max-root-pages` (default 25) limits new top-level texts so the remaining budget can be used for chapters.
- Inspects root-page metadata for chapter links even when the root text is already in the manifest, allowing later runs to continue collecting chapters without redownloading roots.
- Converts rendered MediaWiki HTML into plain text, keeping the page content and skipping common navigation/reference elements.
- Rejects short/non-Russian pages and obvious contents-only pages.
- Reports rejection counts by reason (empty, too short, non-Russian, contents
  page), text-length statistics, and a few examples so filter problems can be
  diagnosed without guessing.
- Removes exact normalized duplicates and preserves existing manifest entries.
- Search results are only candidate works; quality and copyright status still
  need human review. Check each page's rights notice and preserve attribution.
- Wikisource may contain public-domain and freely licensed works. Share-alike
  licenses such as CC BY-SA have obligations; review before redistribution
  or model release.
- The collector does not fact-check, OCR-correct, or guarantee that all linked
  chapters are complete. Some books use a different page structure and will
  need a source-specific adapter.
- Downloaded texts are local training data and are not committed to Git.

After reviewing the corpus, train the tokenizer on the whole pretraining
directory, including your own text files:

\`\`\`powershell
py -3.15 -m engine.shlepa.train_tokenizer --input data/pretrain --output data/local/tokenizer-pretrain.json --vocab-size 8192 --min-frequency 2
\`\`\`
