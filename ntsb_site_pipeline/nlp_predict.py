"""
Load saved TF-IDF + SGD pipelines from info_models / refine_models (4_NLP.ipynb). Inference only.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from ntsb_site_pipeline.config import INFO_MODELS_DIR, REFINE_MODELS_DIR
INFO_TARGETS = [
    "Findings",
    "ProbableCause",
    "AirportID",
    "PurposeOfFlight",
    "HighestInjuryLevel",
    "AirCraftDamage",
    "NumberOfEngines",
    "Condition_of_Light",
]

REFINE_TARGETS = [
    "Lowest_Cloud_Condition",
    "Wind_Info",
    "Lowest_Ceiling",
    "Visibility",
]


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _info_model_path(col: str) -> Path:
    safe = str(col).strip().replace(" ", "_")
    return INFO_MODELS_DIR / f"{safe}_tfidf_sgd_info_extract.pkl"


def _refine_model_path(col: str) -> Path:
    safe = str(col).strip().replace(" ", "_")
    return REFINE_MODELS_DIR / f"{safe}_tfidf_sgd_unknown_refine.pkl"


def _should_fill_info(series: pd.Series, col: str) -> bool:
    if col not in series.index:
        return True
    v = series.get(col)
    if pd.isna(v):
        return True
    s = str(v).strip()
    return s == "" or s.lower() == "nan"


def _simplify_refinement(val: Any, col_name: str) -> Any:
    """Match refine notebook: unknown -> NaN for training mask; here we test unknown-like."""
    import numpy as np

    val = str(val).strip() if pd.notna(val) else ""
    if val.lower() in ["unknown", "unkown", "nan", "", "none", ".", "?"]:
        return np.nan
    if col_name in ["Lowest_Cloud_Condition", "Lowest_Ceiling"] and "/" in val:
        return val.split("/")[0].strip()
    if col_name == "Wind_Info" and "/" in val:
        return val.split("/")[0].strip()
    return val


def _needs_refine(series: pd.Series, col: str) -> bool:
    v = _simplify_refinement(series.get(col, ""), col)
    try:
        import numpy as np

        return pd.isna(v)
    except Exception:
        return True


def apply_nlp_models(row: pd.Series, clean_col: str = "clean_text") -> Dict[str, Any]:
    """
    Fill missing / unknown targets using saved pipelines. Returns dict of predictions added.
    """
    text = str(row.get(clean_col, "") or "")
    if not text.strip():
        return {}

    out: Dict[str, Any] = {}
    series = row

    for col in INFO_TARGETS:
        path = _info_model_path(col)
        if not path.is_file():
            continue
        if not _should_fill_info(series, col):
            continue
        try:
            pipe = _load_pickle(path)
            pred = pipe.predict([text])[0]
            out[col] = pred
            series = series.copy()
            series[col] = pred
        except Exception as exc:  # noqa: BLE001
            out[f"{col}_error"] = str(exc)

    for col in REFINE_TARGETS:
        path = _refine_model_path(col)
        if not path.is_file():
            continue
        if not _needs_refine(series, col):
            continue
        try:
            pipe = _load_pickle(path)
            pred = pipe.predict([text])[0]
            out[f"{col}_refined"] = pred
            series = series.copy()
            series[col] = pred
        except Exception as exc:  # noqa: BLE001
            out[f"{col}_refine_error"] = str(exc)

    return out
