"""
Apply 5_Encoding.ipynb logic using fixed ntsb_encoding_map.json (no refit of label encoders).
Geo region: KMeans k=5 fit once on reference ntsb_ml_filled.csv (same as notebook).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from ntsb_site_pipeline.config import ENCODING_MAP_PATH, REFERENCE_CSV_PATH


def _clean_aircraft_damage(val: Any) -> str:
    if pd.isna(val):
        return "Unknown"
    val = str(val).lower()
    severity = {"destroyed": 4, "substantial": 3, "minor": 2, "none": 1, "unknown": 0}
    parts = [p.strip() for p in val.split(",")]
    max_score = -1
    max_label = "Unknown"
    for p in parts:
        score = severity.get(p, 0)
        if score > max_score:
            max_score = score
            max_label = p.capitalize()
    return max_label


def _clean_num_engines(val: Any) -> int:
    if pd.isna(val):
        return 0
    nums = re.findall(r"\d+", str(val))
    if not nums:
        return 0
    return sum(int(n) for n in nums)


def _clean_amateur(val: Any) -> str:
    if pd.isna(val):
        return "False"
    val = str(val).lower()
    if "true" in val:
        return "True"
    return "False"


def _clean_before_slash(val: Any) -> str:
    if pd.isna(val):
        return "Unknown"
    return str(val).split("/")[0].strip()


def _parse_wind(val: Any) -> Tuple[int, int]:
    if pd.isna(val) or str(val).lower() == "unknown":
        return 0, -1
    val = str(val)
    knots_match = re.search(r"(\d+)\s*knots", val)
    speed = int(knots_match.group(1)) if knots_match else 0
    angle_match = re.search(r"(\d+)°", val)
    angle = int(angle_match.group(1)) if angle_match else -1
    return speed, angle


def _map_categorical(value: Any, col: str, encoding_maps: dict) -> int:
    m = encoding_maps.get(col)
    if not isinstance(m, dict) or "Description" in m:
        return 0
    v = "Unknown" if pd.isna(value) else str(value).strip()
    if v == "" or v.lower() == "nan":
        v = "Unknown"
    if v in m:
        return int(m[v])
    for k in m:
        if str(k).lower() == v.lower():
            return int(m[k])
    if "Unknown" in m:
        return int(m["Unknown"])
    return 0


class GeoKMeans:
    def __init__(self) -> None:
        self._model: Optional[KMeans] = None

    def ensure_fitted(self) -> None:
        if self._model is not None:
            return
        path = REFERENCE_CSV_PATH
        if not path.is_file():
            self._model = KMeans(n_clusters=5, random_state=42, n_init=10)
            self._model.fit(np.array([[0.0, 0.0]] * 10))
            return
        df = pd.read_csv(path, nrows=50000)
        lon_col = "Longitude " if "Longitude " in df.columns else "Longitude"
        if "Latitude" not in df.columns or lon_col not in df.columns:
            self._model = KMeans(n_clusters=5, random_state=42, n_init=10)
            self._model.fit(np.array([[37.0, -120.0]] * 10))
            return
        coords = df[["Latitude", lon_col]].copy()
        coords = coords.apply(pd.to_numeric, errors="coerce")
        coords = coords.fillna(coords.mean())
        self._model = KMeans(n_clusters=5, random_state=42, n_init=10)
        self._model.fit(coords.values)

    def predict_one(self, lat: Any, lon: Any) -> int:
        self.ensure_fitted()
        la = float(pd.to_numeric(lat, errors="coerce") or 0.0)
        lo = float(pd.to_numeric(lon, errors="coerce") or 0.0)
        if np.isnan(la):
            la = 0.0
        if np.isnan(lo):
            lo = 0.0
        return int(self._model.predict(np.array([[la, lo]]))[0])


_geo = GeoKMeans()


def load_encoding_maps() -> dict:
    with open(ENCODING_MAP_PATH, encoding="utf-8") as f:
        return json.load(f)


def encode_row(row: pd.Series, encoding_maps: Optional[dict] = None) -> Dict[str, Any]:
    """Return numeric feature dict aligned with ntsb_encoded.csv style."""
    if encoding_maps is None:
        encoding_maps = load_encoding_maps()

    s = row.copy()
    out: Dict[str, Any] = {}

    simple_cats = [
        "EventType",
        "City",
        "Make",
        "Model",
        "AirCraftCategory",
        "EngineType",
        "Scheduled",
        "PurposeOfFlight",
        "FAR",
        "WeatherCondition",
        "Operator",
        "Condition_of_Light",
        "Visibility",
        "State",
        "HighestInjuryLevel",
        "Findings",
        "ProbableCause",
        "AirportID",
    ]
    for col in simple_cats:
        enc_name = f"{col}_Encoded"
        if col not in s.index:
            s[col] = "Unknown"
        out[enc_name] = _map_categorical(s.get(col), col, encoding_maps)

    s["AmateurBuilt_Clean"] = _clean_amateur(s.get("AmateurBuilt", "false"))
    s["HasSafetyRec_Clean"] = str(s.get("HasSafetyRec", False)).replace("nan", "False")
    out["AmateurBuilt_Encoded"] = _map_categorical(s["AmateurBuilt_Clean"], "AmateurBuilt", encoding_maps)
    out["HasSafetyRec_Encoded"] = _map_categorical(s["HasSafetyRec_Clean"], "HasSafetyRec", encoding_maps)

    out["NumberOfEngines_Clean"] = _clean_num_engines(s.get("NumberOfEngines", 0))

    damage_txt = _clean_aircraft_damage(s.get("AirCraftDamage"))
    out["AirCraftDamage_Encoded"] = _map_categorical(damage_txt, "AirCraftDamage", encoding_maps)

    for col in ["Lowest_Cloud_Condition", "Lowest_Ceiling"]:
        ct = _clean_before_slash(s.get(col, "Unknown"))
        out[f"{col}_Encoded"] = _map_categorical(ct, col, encoding_maps)

    speed, angle = _parse_wind(s.get("Wind_Info"))
    out["Wind_Speed_Knots"] = speed
    out["Wind_Angle"] = angle

    lon_col = "Longitude " if "Longitude " in s.index else "Longitude"
    lat = s.get("Latitude")
    lon = s.get(lon_col, s.get("Longitude"))
    out["Geo_Region_Cluster"] = _geo.predict_one(lat, lon)

    for col in [
        "FatalInjuryCount",
        "SeriousInjuryCount",
        "MinorInjuryCount",
        "OnboardInjuryCount",
        "OnGroundInjuryCount",
    ]:
        if col in s.index:
            out[col] = int(float(pd.to_numeric(s[col], errors="coerce") or 0))
        else:
            out[col] = 0

    out["NtsbNo"] = s.get("NtsbNo", "UNKNOWN")
    return out
