# Shlepa SFT Factory

Generate an initial Russian supervised fine-tuning dataset from reviewed seed topics using several interchangeable answer providers.

## Providers

- Gemini: `GEMINI_API_KEY`, optional `GEMINI_MODEL` (default `gemini-2.5-flash`).
- OpenAI-compatible: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` (default `https://api.openai.com/v1`) and `OPENAI_MODEL` (default `gpt-4o-mini`). This adapter also supports compatible gateways.
- Ollama: optional local service, `OLLAMA_BASE_URL` (default `http://localhost:11434`) and `OLLAMA_MODEL` (default `qwen2.5:7b`).

No key is written to a file. Set only the environment variables for providers you actually have access to.

## First run

From the repository root in PowerShell:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_KEY"
# Optional:
# $env:OPENAI_API_KEY = "YOUR_OPENAI_KEY"
# $env:OPENAI_BASE_URL = "https://api.openai.com/v1"
# $env:OPENAI_MODEL = "gpt-4o-mini"
# $env:OLLAMA_MODEL = "your-local-model"

py -3.15 -m engine.data.sft_factory --providers gemini --target 100 --output runs/sft-factory-100
```

For load-balanced generation across configured providers, list them all:

```powershell
py -3.15 -m engine.data.sft_factory --providers gemini,openai,ollama --target 100 --output runs/sft-factory-100
# If interrupted, repeat with:
py -3.15 -m engine.data.sft_factory --providers gemini,openai,ollama --target 100 --output runs/sft-factory-100 --resume
```

To add a second-pass LLM review (extra API calls and cost):

```powershell
py -3.15 -m engine.data.sft_factory --providers gemini,openai --reviewer gemini --target 100 --output runs/sft-factory-reviewed
```

The factory skips providers whose required configuration is absent and reports them. Provider errors trigger a fallback attempt with the other configured providers. Generation is distributed round-robin across available providers; if one fails for a task, the factory tries the remaining configured providers before rejecting it.

## Output

- `train.jsonl` and `validation.jsonl`: compatible with `engine.shlepa.train`.
- `report.json`: accepted/rejected counts, provider counts, category balance and limitations.

Variants derived from the same seed are assigned to the same split to prevent train/validation leakage. The default 100-task run is a first pipeline milestone, not a promise of 100 accepted records: the seed file and quality checks determine the actual count.

## Quality caveats

Built-in checks reject malformed, empty, overly long, URL-containing, placeholder, duplicate and obviously non-Russian text. Optional LLM review is a useful second opinion, not a fact-checking oracle. The seed bank currently controls topic coverage; paraphrasing a seed does not add new factual knowledge. Inspect the report and manually review factual examples before training.
