# Multi-Source Corpus Collector

This collector supplements the Wikisource adapter with three independent Russian
Wikimedia sources: Russian Wikipedia, Russian Wikibooks, and Russian Wikiversity. It uses MediaWiki
plain-text extracts, so it does not need to download and parse rendered HTML.

## Run

From the repository root:

```powershell
py -3.15 -m engine.data.collect_multisource --max-pages 20 --limit-per-query 3
```

The collector searches all three sources, downloads article/course extracts, filters
empty, short, and non-Russian texts, removes normalized exact duplicates, and writes
UTF-8 text files into `data/pretrain/collected/`. Its final statistics separate
rejections by reason and report accepted character counts globally and per source.

It writes its own `manifest_multisource.jsonl`, keeping source/page IDs
namespaced (for example `wikipedia:123`) so IDs cannot collide with the
existing Wikisource manifest. Existing text files and manifests are preserved.
The default request timeout is 15 seconds and the default is two attempts per
request. Requests are spaced at least three seconds apart. Temporary failures
use a conservative backoff (15 seconds, then 30 seconds, capped at 120 seconds)
and honor a longer server-provided `Retry-After` value. After two consecutive
failed searches, the collector abandons that source and moves to the next one. The page budget is divided across available
sources so the first source cannot consume the entire run. The budget counts
accepted documents rather than raw search candidates: short or unsuitable pages
do not prevent later candidates from being tried. A failed page batch is skipped;
collection continues.

## Attribution and licensing

Every manifest record contains a source URL and a license-review note.
Wikipedia, Wikibooks, and Wikiversity content is commonly published under CC BY-SA terms,
but individual pages and revisions can have additional notices. Verify the
specific page's license, preserve attribution, and comply with share-alike
requirements before redistribution or model release.

Downloaded texts remain local and are not committed to Git. The collector
does not fact-check articles or guarantee textbook completeness.
