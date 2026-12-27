# Cleaned pretraining corpus

Create a conservative cleaned copy after running the corpus audit:

```powershell
py -3.15 -m engine.data.audit_corpus
py -3.15 -m engine.data.clean_corpus
```

The cleaner never deletes or edits original files. It copies files marked `ok`
by the audit and only attempts automatic cleanup for Taiga documents whose
sole flag is a long repeated-character run. Repeated punctuation/symbol runs
are reduced to three characters. Repeated letters are not rewritten; if a
Taiga file remains flagged after cleanup, it is excluded for manual review.

Other flagged files (including short seed texts and Wikisource pages with
high symbol ratios) are excluded from the cleaned copy rather than guessed
at. The output is `data/pretrain/cleaned`; a `cleaning_report.json` records
included and excluded files. If the output directory already exists, move it
aside before running the cleaner again.

After cleaning, audit the result separately:

```powershell
py -3.15 -m engine.data.audit_corpus --input data/pretrain/cleaned --report data/pretrain/cleaned/audit_report.json
```

Review the report before training. A clean audit is a heuristic check, not a
guarantee of semantic quality or license compliance.
