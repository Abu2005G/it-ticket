# IT Ticket Resolution Assistant

Retrieve-then-reason pipeline from the system design: calibrated classifier → hybrid search (BM25 + vectors + cross-encoder rerank) → confidence gate → DeepSeek writer (Flash for routine, Pro for severe/uncertain) that may only cite retrieved evidence → audit log. It **recommends only**; it never closes tickets or touches the ITSM tool.

## Layout

| Path | Component (design section) |
|---|---|
| `app/ingest.py` | Ingestion, normalisation, PII masking |
| `app/indexer.py`, `app/filters.py` | Indexer: FTS5 (BM25) + ChromaDB, one filter spec for both |
| `app/retriever.py` | BM25 + vector → RRF (k=60) → rerank top 50 → top 10 |
| `app/classifier.py` | Calibrated logistic regression per label; subcategory constrained to parent |
| `app/duplicates.py` | Duplicate detector (open tickets, same service, recent, high rerank) |
| `app/gate.py`, `app/router.py` | Confidence gate (pre/post LLM), Flash/Pro router |
| `app/llm.py`, `app/citations.py` | DeepSeek client (retry → Ollama fallback), Pydantic schema, citation check |
| `app/pipeline.py` | `Assistant.analyze / search / add_feedback / resolve / get_run`, replay check |
| `app/metrics.py`, `app/api.py` | MTTR + feedback metrics, FastAPI endpoints |
| `console.py` | Streamlit analyst console (calls the API only) |
| `scripts/` | build_data, build_index, train, tune_gate, evaluate, simulate_mttr, retrain |
| `config.yaml` | Routing rules, thresholds, users, prices, groups |

## Run it

```bash
uv venv --python 3.11 .venv && uv pip install -p .venv/bin/python -r requirements.txt
cp .env.example .env            # add DEEPSEEK_API_KEY (without it, Low-band/escalation paths still work; fixes are not written)

.venv/bin/python scripts/build_data.py     # 1. synthetic tickets + KB -> SQLite
.venv/bin/python scripts/build_index.py    # 2. indexes (train split + open tickets)
.venv/bin/python scripts/train.py          # 3. classifier
.venv/bin/python scripts/tune_gate.py      # 5. gate thresholds on the validation split
.venv/bin/python scripts/evaluate.py       # 7. report -> reports/evaluation.md  (add --runs 50 for end-to-end + rating sheet)

.venv/bin/uvicorn app.api:app --port 8000  # API  (docs at /docs)
.venv/bin/streamlit run console.py         # console
.venv/bin/python -m pytest                 # tests (offline, no model downloads)
```

First run downloads `bge-small-en-v1.5` (~130 MB), `bge-reranker-v2-m3` (~2.2 GB) and, via Presidio, the spaCy `en_core_web_sm` model. After the first download set `HF_HUB_OFFLINE=1` so start-up skips Hub network checks (they can stall for minutes on a slow link). If a model can't load, the code falls back to hashing embeddings / a lexical reranker / regex-only masking with a log warning.

Demo analysts: `alice` (level 1), `bob` (2), `carol` (3). Restricted tickets and KB are filtered **before** ranking, so they never reach the screen, prompt or export.

## Things to know

- **Data is synthetic** (`is_synthetic=1`, template-generated), so classification scores are optimistic. Priority is the weakest label because it depends on impact wording only.
- **Index = train split + open tickets.** Test tickets are never indexed, so retrieval metrics are honest. For a production-style index: `build_index.py --splits train,val,test,open`.
- **MTTR is a simulation.** `scripts/simulate_mttr.py` applies assumed per-band time-saving factors to replayed tickets; replace them with timed-analyst measurements and state this in the report.
- **Privacy.** Only PII-masked text and access-filtered excerpts reach DeepSeek; the exact prompt is stored on each run. Confirm that policy before using real data.
- **Resolution ratings (1-5)** need a human: `evaluate.py --runs 50` writes `reports/analyst_rating_sheet.csv`.
- Reranker retraining from feedback is stubbed to a pairs export (`scripts/retrain.py`); the fine-tune itself is not implemented.
