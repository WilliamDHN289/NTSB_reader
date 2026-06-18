"""
NTSB PDF inference UI — FastAPI backend.

Run from this directory:
  uvicorn web_app:app --reload --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/

Endpoints:
  GET  /                 -> single-page UI (static/index.html)
  POST /api/infer        -> run whole pipeline, return final JSON in one shot
  POST /api/infer/stream -> run pipeline, stream one NDJSON line per stage
  GET  /api/health       -> liveness probe
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Iterator

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ntsb_site_pipeline.cluster_nn import get_cluster_index, strip_outcome_language
from ntsb_site_pipeline.encode_infer import encode_row, load_encoding_maps
from ntsb_site_pipeline.nlp_predict import apply_nlp_models
from ntsb_site_pipeline.pdf_text import extract_text_from_pdf_bytes
from ntsb_site_pipeline.preprocess import preprocess_fulltext_to_row

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(title="NTSB Narrative Inference", version="2.0")

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_encoding_maps_cache = None

# Columns surfaced in the "filled fields" table, in display order.
FILLED_COLS = [
    "NtsbNo",
    "City",
    "State",
    "ProbableCause",
    "Findings",
    "AirportID",
    "PurposeOfFlight",
    "HighestInjuryLevel",
    "AirCraftDamage",
    "NumberOfEngines",
    "Condition_of_Light",
    "Lowest_Cloud_Condition",
    "Wind_Info",
    "Lowest_Ceiling",
    "Visibility",
]


def _maps():
    global _encoding_maps_cache
    if _encoding_maps_cache is None:
        _encoding_maps_cache = load_encoding_maps()
    return _encoding_maps_cache


def _clean(v: Any) -> Any:
    return None if isinstance(v, float) and pd.isna(v) else v


def run_pipeline_stages(pdf_bytes: bytes, filename: str) -> Iterator[Dict[str, Any]]:
    """
    Generator that yields one event dict per pipeline stage as it completes.

    Each event: {"stage": <id>, "status": "running"|"done"|"error",
                 "label": <human title>, "ms": <elapsed ms>, "data": {...}}
    The final event has stage == "complete" with the full aggregated payload.
    """
    t_all = time.perf_counter()

    # Stage 1 — PDF text extraction (2_full_text_extract)
    yield {"stage": "extract", "status": "running", "label": "Extracting text from PDF"}
    t = time.perf_counter()
    fulltext = extract_text_from_pdf_bytes(pdf_bytes)
    if not fulltext.strip():
        raise HTTPException(422, "No extractable text from PDF (it may be scanned images).")
    pages_hint = fulltext.count("\f") + 1
    yield {
        "stage": "extract",
        "status": "done",
        "label": "PDF text extracted",
        "ms": round((time.perf_counter() - t) * 1000),
        "data": {
            "characters": len(fulltext),
            "words": len(fulltext.split()),
            "approx_pages": pages_hint,
            "preview": fulltext[:2500],
        },
    }

    # Stage 2 — Preprocess / section parse (3_pre_process)
    yield {"stage": "preprocess", "status": "running", "label": "Parsing report sections"}
    t = time.perf_counter()
    row = preprocess_fulltext_to_row(fulltext, ntsb_fallback=filename[:32])
    yield {
        "stage": "preprocess",
        "status": "done",
        "label": "Sections parsed & normalized",
        "ms": round((time.perf_counter() - t) * 1000),
        "data": {
            "NtsbNo": _clean(row.get("NtsbNo")),
            "City": _clean(row.get("City")),
            "State": _clean(row.get("State")),
            "Make": _clean(row.get("Make")),
            "Model": _clean(row.get("Model")),
            "clean_text_chars": len(str(row.get("clean_text", "") or "")),
        },
    }

    # Stage 3 — NLP model inference (4_NLP)
    yield {"stage": "nlp", "status": "running", "label": "Running TF-IDF + SGD models"}
    t = time.perf_counter()
    nlp_added = apply_nlp_models(row)
    merged = row.copy()
    for k, v in nlp_added.items():
        if not k.endswith("_error") and not k.endswith("_refine_error"):
            merged[k] = v
    predicted = {k: _clean(v) for k, v in nlp_added.items() if not k.endswith("_error")}
    yield {
        "stage": "nlp",
        "status": "done",
        "label": "Missing fields predicted",
        "ms": round((time.perf_counter() - t) * 1000),
        "data": {
            "num_fields_predicted": len(predicted),
            "predictions": predicted,
        },
    }

    # Stage 4 — Encoding (5_Encoding)
    yield {"stage": "encode", "status": "running", "label": "Encoding numeric features"}
    t = time.perf_counter()
    encoded = encode_row(merged, _maps())
    yield {
        "stage": "encode",
        "status": "done",
        "label": "Feature vector encoded",
        "ms": round((time.perf_counter() - t) * 1000),
        "data": {
            "num_features": len(encoded),
            "features": {str(k): _clean(v) for k, v in encoded.items()},
        },
    }

    # Stage 5 — Nearest cluster / mechanism (6_clustering)
    yield {"stage": "cluster", "status": "running", "label": "Matching accident-mechanism cluster"}
    t = time.perf_counter()
    stripped = strip_outcome_language(str(merged.get("clean_text", "") or ""))
    state_for_cluster = str(merged.get("State", "") or "Unknown")
    cluster_info = get_cluster_index().nearest_cluster(stripped, state_for_cluster)
    yield {
        "stage": "cluster",
        "status": "done",
        "label": "Closest historical mechanism found",
        "ms": round((time.perf_counter() - t) * 1000),
        "data": cluster_info,
    }

    # Aggregate final payload (same shape as POST /api/infer)
    filled_cols = {k: merged.get(k) for k in FILLED_COLS if k in merged.index}
    payload = {
        "ok": True,
        "filename": filename,
        "total_ms": round((time.perf_counter() - t_all) * 1000),
        "extracted_text_preview": fulltext[:2500],
        "filled_columns": {str(k): _clean(v) for k, v in filled_cols.items()},
        "nlp_model_outputs": nlp_added,
        "encoded_features": encoded,
        "accident_mechanism_estimate": {
            "summary": "Nearest historical cluster (narrative-embedding similarity, same pipeline as 6_clustering.py).",
            **cluster_info,
        },
    }
    yield {"stage": "complete", "status": "done", "label": "Pipeline complete", "data": payload}


@app.get("/", response_class=HTMLResponse)
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        return HTMLResponse(
            "<p>Missing static/index.html. Add the frontend file next to web_app.py.</p>",
            status_code=500,
        )
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.post("/api/infer/stream")
async def infer_stream(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(400, "Empty file.")
    filename = file.filename

    def _gen() -> Iterator[bytes]:
        try:
            for event in run_pipeline_stages(pdf_bytes, filename):
                yield (json.dumps(jsonable_encoder(event)) + "\n").encode("utf-8")
        except HTTPException as exc:
            err = {"stage": "error", "status": "error", "error": exc.detail}
            yield (json.dumps(err) + "\n").encode("utf-8")
        except Exception as exc:  # noqa: BLE001
            err = {
                "stage": "error",
                "status": "error",
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
            yield (json.dumps(err) + "\n").encode("utf-8")

    return StreamingResponse(
        _gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/infer")
async def infer(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    try:
        pdf_bytes = await file.read()
        if not pdf_bytes:
            raise HTTPException(400, "Empty file.")
        payload = None
        for event in run_pipeline_stages(pdf_bytes, file.filename):
            if event.get("stage") == "complete":
                payload = event["data"]
        return JSONResponse(jsonable_encoder(payload))
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        return JSONResponse(
            {"ok": False, "error": str(exc), "traceback": traceback.format_exc()},
            status_code=500,
        )


@app.get("/api/health")
async def health():
    return {"ok": True}
