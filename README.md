---
title: NTSB Narrative Intelligence
emoji: ✈️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: NTSB accident-report PDF to structured safety insights.
---

# NTSB Narrative Intelligence

Upload an NTSB aviation accident-report PDF and watch the full machine-learning pipeline run
live, stage by stage:

1. **Extract** — PyPDF2 pulls the raw text from the PDF (`2_full_text_extract`)
2. **Preprocess** — parse report sections, header fields, and weather; build `clean_text` (`3_pre_process`)
3. **NLP fill** — saved TF-IDF + SGD models predict missing fields (`4_NLP`)
4. **Encode** — map categoricals to codes, parse wind, geo KMeans → numeric feature vector (`5_Encoding`)
5. **Cluster match** — MiniLM embedding → nearest historical accident-mechanism cluster (`6_clustering`)

Runs **fully on CPU**. No GPU and no external API required.

## Run locally

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
uvicorn web_app:app --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

## API

- `GET /` — single-page UI
- `POST /api/infer` — run the whole pipeline, returns final JSON
- `POST /api/infer/stream` — run the pipeline, streams one NDJSON line per stage
- `GET /api/health` — liveness probe
