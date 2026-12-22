# NexusRAG Demo

A small, self-contained RAG comparison dashboard running **Baseline A (Dense-only)** and **Baseline B (Hybrid: Dense + BM25, RRF)** side-by-side over public SEBI and RBI regulatory PDFs.

Built from scratch with strict isolation from existing projects and Docker containers (`nexusdemo*` resources only, bound to `127.0.0.1`).

## Architecture & Models

- **Vector store:** Qdrant (`nexusdemo-qdrant` container on `127.0.0.1:16333`, or `QDRANT_MODE=local` embedded mode), single collection `nexusdemo_chunks` with named `dense` and `sparse` (`Modifier.IDF`) vectors.
- **Dense embeddings:** NVIDIA NIM (`nvidia/nemotron-3.5-embed-1b` via `https://integrate.api.nvidia.com/v1`).
- **Sparse embeddings:** Local CPU FastEmbed (`Qdrant/bm25`, cached under `./.cache/fastembed`).
- **LLM generator:** NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`), temperature `0`, prompt `gen_demo_v1`, on-disk SHA-256 response cache (`./data/cache`), with `extractive` and `off` offline fallback modes.
- **Backend & Dashboard:** FastAPI + Uvicorn (`127.0.0.1:18000`) serving a zero-build static page (`static/index.html`, `app.js`, `styles.css`, vendored `Chart.js`).

## Ports

- Dashboard & API: `http://127.0.0.1:18000`
- Qdrant HTTP: `http://127.0.0.1:16333`
- Qdrant gRPC: `http://127.0.0.1:16334`

## First-Time Setup (Windows PowerShell)

1. Activate the virtual environment (already installed in `.venv`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Add your NVIDIA NIM API key to `.env` (`NVIDIA_API_KEY=...`).
3. Run preflight & start Qdrant:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1
   docker compose -p nexusdemo -f docker-compose.yml up -d
   ```
4. Ingest corpus (embeds `data/chunks.jsonl` via NVIDIA NIM + BM25 and upserts into Qdrant):
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\ingest.ps1 --skip-chunk
   ```
   *(To re-parse PDFs and rebuild everything from scratch: `scripts\ingest.ps1 --recreate`.)*
5. Validate evaluation questions & warm the preset cache:
   ```powershell
   .\.venv\Scripts\python.exe scripts\validate_eval_set.py
   powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1
   .\.venv\Scripts\python.exe scripts\warm_cache.py
   ```

## Start / Stop

- **Start:** `powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1` (or `scripts/start_demo.sh` on bash)
- **Stop:** `powershell -ExecutionPolicy Bypass -File scripts\stop_demo.ps1` (or `scripts/stop_demo.sh` on bash)
- **Verify isolation:** `powershell -ExecutionPolicy Bypass -File scripts\isolation_check.ps1 verify`

## Switching `LLM_MODE`

In `.env`, set `LLM_MODE` to:
- `nim` — live NVIDIA NIM generation (`nvidia/nemotron-3.5-super-vl-120b-a12b`), falls back to `extractive` (`degraded: true`) on error/offline.
- `extractive` — completely offline query-term sentence extractor with `[E#]` citations.
- `off` — retrieval only (`answer: null`).

Restart the demo (`stop_demo.ps1` then `start_demo.ps1`) after editing `.env`.

## Rehearsal Checklist

1. Run `scripts\isolation_check.ps1 verify` (`ISOLATION OK`).
2. Start the demo and open `http://127.0.0.1:18000`.
3. Confirm all status chips are green, press `P` for Presenter mode.
4. Run `scripts\smoke_test.py` and confirm all 6 presets return `Cached` with Wi-Fi off.

## What This Demo Does NOT Include

Docling layout parsing · GraphRAG · query router · NeMo Guardrails · Langfuse · RAGAS · cross-encoder reranker · red-teaming · Node/Next.js build chain · user accounts.

## Known Limitations

- **Corpus & sample size:** 250 PDFs (50% of `SEBI-RBI-Docs`) and a small benchmark set; differences are indicative, not statistically significant.
- **Simple parser/tables:** Uses PyMuPDF text extraction; scanned PDFs (1 doc) yield 0 text and complex multi-column tables are flattened as text (the full project uses Docling).
- **No reranker / judge:** Evaluates retrieval (Recall@k, MRR, latency) and citation validity; automated answer faithfulness judging is deferred to the full project.

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Port already in use | Another process on 16333/16334/18000 | Pick a free port in `.env`; never stop existing services |
| Qdrant chip red | Container stopped or wrong port | `docker compose -p nexusdemo -f docker-compose.yml up -d` |
| Dense embedding error | Missing/invalid `NVIDIA_API_KEY` | Set `NVIDIA_API_KEY` in `.env` and re-run `ingest.ps1 --skip-chunk` |
| LLM answers show Degraded | Offline / bad key / rate limit | Set `LLM_MODE=extractive` or use cached presets |
