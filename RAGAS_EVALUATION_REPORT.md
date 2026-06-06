# RAGAS Evaluation — Diagnostic & Fix Report

**Overview**

This document records the debugging steps, code fixes, test commands, and recommendations performed while running and fixing the RAGAS evaluation in this repository.

**Repository files touched**
- [evaluate_rag.py](evaluate_rag.py)

**Problem summary**

While running the RAGAS evaluation via:

```powershell
$env:AZURE_OPENAI_EMBEDDING_DEPLOYMENT="embedding-model"
.\ragas-venv\Scripts\python.exe evaluate_rag.py --write-json
```

Two issues were observed:

1. A TypeError when converting RAGAS metric results to floats:
   - `TypeError: float() argument must be a string or a real number, not 'list'`
2. A BadRequest error from Azure requests with message: `Please submit an `input`.` when the `AZURE_OPENAI_ENDPOINT` environment variable was set to a full deployment URL (included path/query).

These caused the evaluation to either fail or produce `nan` metric scores.

**What I changed (summary)**

1. Robust metric conversion
   - File: [evaluate_rag.py](evaluate_rag.py)
   - Function updated: `score_value(results, metric_name)`
   - Problem: RAGAS returns metric values in slightly different shapes across versions: plain float, numpy scalar, single-element list, or multi-element list. Original code attempted float() then .item(), which failed for lists.
   - Fix: Handle these cases explicitly:
     - If `value` is list/tuple and length == 1 => return that element as float.
     - If `value` is list/tuple and length > 1 => return mean of elements.
     - If `value` has `.item()` (numpy scalar) => use it.
     - Else => attempt `float(value)`.

2. Validate Azure endpoint early
   - File: [evaluate_rag.py](evaluate_rag.py)
   - Problem: Users sometimes set `AZURE_OPENAI_ENDPOINT` to the full embeddings URL (e.g. `https://<resource>.openai.azure.com/openai/deployments/<d>/embeddings?api-version=...`). The Azure client expects a base host and deployment name separately; passing the full URL caused malformed requests and server errors complaining about empty input.
   - Fix: Added a small validator that ensures `AZURE_OPENAI_ENDPOINT` is a base URL (has scheme and host, and no path/query except `/`). If validation fails, a descriptive RuntimeError is raised explaining the correct format and instructing to set the embedding deployment via `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`.
   - The validated base endpoint is used to construct `AzureChatOpenAI` and `AzureOpenAIEmbeddings` clients.

**Commands to reproduce locally**

1. Typical evaluation run (PowerShell):

```powershell
# Activate virtualenv
.\ragas-venv\Scripts\Activate.ps1

# Required environment variables (example values) — DO NOT include path/query in the endpoint
$env:AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com"
$env:AZURE_OPENAI_EMBEDDING_DEPLOYMENT="embedding-model"
$env:AZURE_OPENAI_API_KEY="<your-api-key>"
# Optional: $env:AZURE_OPENAI_EVAL_DEPLOYMENT

# Run evaluation and write JSON
.\ragas-venv\Scripts\python.exe evaluate_rag.py --write-json
```

2. Quick embedding client smoke-test (no heavy RAGAS run)

```powershell
.\ragas-venv\Scripts\python.exe - <<'PY'
from langchain_openai import AzureOpenAIEmbeddings
import os
emb = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION","2023-05-15"),
    azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
)
print("Embedding client created. Embedding test...")
print(emb.embed_documents(["hello world"])[0][:8])
PY
```

3. Minimal unit test for `score_value` (no Azure):

Create `test_score_value.py` alongside `evaluate_rag.py` with:

```python
from evaluate_rag import score_value

cases = [
    ({'m': [0.75]}, 'm'),
    ({'m': [0.2, 0.4]}, 'm'),
    ({'m': 0.33}, 'm'),
]

for res, name in cases:
    print(name, '->', score_value(res, name))
```

Run:

```powershell
.\ragas-venv\Scripts\python.exe test_score_value.py
```

Expected output:
- single-element list -> that value
- multi-element list -> mean
- direct float -> same float

**Observed test runs (from session)**

- After fixing `score_value`, running the full evaluation produced valid numeric scores.
- After validating endpoint and using correct base endpoint, the script completed successfully and printed example scores such as:
  - Faithfulness: 0.55 (one run)
  - Faithfulness: 0.80 (subsequent run)
  - Answer Relevancy / Context Precision values varied across runs

**Deprecation notes & recommendations**

- `ragas.metrics` imports are deprecated. The code currently uses:
  ```python
  from ragas.metrics import answer_relevancy, context_precision, faithfulness
  ```
  Replace with `ragas.metrics.collections` when you have time, e.g.:
  ```python
  from ragas.metrics.collections import answer_relevancy, context_precision, faithfulness
  ```

- `LangchainLLMWrapper` and `LangchainEmbeddingsWrapper` are deprecated in `ragas`. Consider migrating to the modern factories / providers:
  - `ragas.llms.llm_factory`
  - `ragas.embeddings.embedding_factory` or providers such as `OpenAIEmbeddings`.

**Files changed**
- [evaluate_rag.py](evaluate_rag.py) — added robust `score_value` behavior and endpoint validation.

**Next suggested steps**

- Commit the changes to `evaluate_rag.py`.
- Optionally update the code to use `ragas.metrics.collections` and the newer embedding/LLM factories to remove deprecation warnings.
- Add the `test_score_value.py` unit test to the repository (small and useful), or integrate into your test runner.
- Update project `README.md` or add a short `DEVELOPMENT.md` documenting the required env var formats (especially `AZURE_OPENAI_ENDPOINT` vs deployment names).

---

If you want, I can:
- Commit the current changes, or
- Add `test_score_value.py` and run it now, or
- Create/append a short README section documenting the env var formats.

Tell me which of the above you prefer and I'll proceed.
