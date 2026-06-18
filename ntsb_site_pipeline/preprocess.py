"""
Preprocess full NTSB report text into a single-row feature dict (3_pre_process.ipynb logic).
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

import pandas as pd

# Section headers (order matters) — from 3_pre_process.ipynb
FIELDS = [
    "Location:",
    "Accident Number:",
    "Date & Time:",
    "Registration:",
    "Aircraft:",
    "Aircraft Damage:",
    "Defining Event:",
    "Injuries:",
    "Flight Conducted Under:",
    "Analysis",
    "Probable Cause and Findings",
    "Factual Information",
    "Pilot Information",
    "Aircraft and Owner/Operator Information",
    "Meteorological Information and Flight Plan",
    "Airport Information",
    "Wreckage and Impact Information",
    "Administrative Information",
]

_PATTERN = r"|".join(
    [rf"(?P<{re.sub(r'[^A-Za-z0-9]+', '_', f)}>{re.escape(f)})" for f in FIELDS]
)


def _extract_sections(text: str) -> Dict[str, Optional[str]]:
    if not text:
        return {re.sub(r"[^A-Za-z0-9]+", "_", f): None for f in FIELDS}

    matches = [(m.lastgroup, m.start()) for m in re.finditer(_PATTERN, text, flags=re.IGNORECASE)]
    sections: Dict[str, Optional[str]] = {}
    for i, (field, start) in enumerate(matches):
        end = matches[i + 1][1] if i + 1 < len(matches) else len(text)
        content = text[start:end].split(":", 1)[-1].strip()
        sections[field] = content
    for f in FIELDS:
        key = re.sub(r"[^A-Za-z0-9]+", "_", f)
        if key not in sections:
            sections[key] = None
    return sections


def clean_date(date_str: Any) -> Any:
    if pd.isna(date_str):
        return date_str
    return str(date_str).replace("T", " ").replace("Z", "")


def extract_meteo_info(text: Any) -> Dict[str, str]:
    if not isinstance(text, str):
        return {
            "Condition_of_Light": "Unknown",
            "Lowest_Cloud_Condition": "Unknown",
            "Wind_Info": "Unknown",
            "Lowest_Ceiling": "Unknown",
            "Visibility": "Unknown",
        }

    light_match = re.search(r"Condition of Light:\s*([A-Za-z\s]+)", text)
    light = light_match.group(1).strip() if light_match else "Unknown"

    cloud_match = re.search(
        r"Lowest Cloud Condition:\s*(.*?)(?=\s+(?:Wind|Lowest|Visibility|Altimeter|Temperature|$))",
        text,
    )
    cloud = cloud_match.group(1).strip() if cloud_match else "Unknown"

    wind_combined_match = re.search(
        r"Wind Speed/Gusts,\s*Direction:\s*(.*?)(?=\s+(?:Lowest|Visibility|Altimeter|$))",
        text,
    )
    if wind_combined_match:
        wind = wind_combined_match.group(1).strip()
    else:
        speed_match = re.search(
            r"Wind Speed/Gusts:\s*(.*?)(?=\s+(?:Wind Direction|Lowest|Visibility|$))",
            text,
        )
        dir_match = re.search(
            r"Wind Direction:\s*(.*?)(?=\s+(?:Lowest|Visibility|Altimeter|$))",
            text,
        )
        speed = speed_match.group(1).strip() if speed_match else ""
        direction = dir_match.group(1).strip() if dir_match else ""
        wind = f"{speed}, {direction}".strip(", ") if (speed or direction) else "Unknown"

    ceiling_match = re.search(
        r"Lowest Ceiling:\s*(.*?)(?=\s+(?:Visibility|Altimeter|Temperature|$))",
        text,
    )
    ceiling = ceiling_match.group(1).strip() if ceiling_match else "Unknown"

    vis_match = re.search(
        r"Visibility:\s*(.*?)(?=\s+(?:Altimeter|Temperature|Type of Flight|$))",
        text,
    )
    visibility = vis_match.group(1).strip() if vis_match else "Unknown"

    return {
        "Condition_of_Light": light,
        "Lowest_Cloud_Condition": cloud,
        "Wind_Info": wind,
        "Lowest_Ceiling": ceiling,
        "Visibility": visibility,
    }


def _clean_meteo_row(row: pd.Series) -> pd.Series:
    """Notebook cell: trim meteo parsing bleed (scalar Series row)."""
    s = row.copy()

    def _col(name: str):
        return s[name] if name in s.index else None

    if "Condition_of_Light" in s.index:
        v = str(_col("Condition_of_Light") or "")
        s["Condition_of_Light"] = re.sub(
            r"(\s|\\n|\n)*Observation Facility.*", "", v, flags=re.IGNORECASE
        ).strip()

    if "Lowest_Cloud_Condition" in s.index:

        def clean_cloud(val):
            st = str(val).strip()
            if st.startswith("Wind Speed") or st.startswith("Visibility"):
                return "Unknown"
            return val

        s["Lowest_Cloud_Condition"] = clean_cloud(s["Lowest_Cloud_Condition"])

    if "Wind_Info" in s.index:

        def clean_wind(val):
            st = str(val).strip()
            if st == "nan":
                return "Unknown"
            if st.startswith("Lowest Ceiling:"):
                return "Unknown"
            if "Turbulence Type" in st:
                st = st.split("Turbulence Type")[0].strip().rstrip(",")
            return st

        s["Wind_Info"] = clean_wind(s["Wind_Info"])

    if "Lowest_Ceiling" in s.index:

        def clean_ceiling(val):
            if pd.isna(val) or str(val).lower() == "nan":
                return "Unknown"
            st = str(val).strip()
            if st.startswith("Visibility"):
                return "Unknown"
            return st

        s["Lowest_Ceiling"] = clean_ceiling(s["Lowest_Ceiling"])

    return s


_US_STATE_ABBR = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}


def _expand_state(token: str) -> str:
    t = token.strip()
    up = t.upper()
    if up in _US_STATE_ABBR:
        return _US_STATE_ABBR[up]
    return t


def parse_header_from_fulltext(fulltext: str) -> Dict[str, Any]:
    """Best-effort structured fields when no CSV row exists."""
    out: Dict[str, Any] = {}
    if not fulltext:
        return out

    m = re.search(r"Accident Number:\s*([A-Za-z0-9]+)", fulltext, re.I)
    if m:
        out["NtsbNo"] = m.group(1).strip()

    # Bound the Location capture at the next known field label. Many NTSB PDFs render
    # several fields on one physical line (e.g. "Location: Palmer, AK Accident Number: ..."),
    # so an unbounded "[^\n]+" would swallow the following fields into the State token.
    m = re.search(
        r"Location:\s*(.*?)\s*(?="
        r"Accident\s+Number:|Date\s*&\s*Time:|Registration:|Aircraft:|Injuries:|$)",
        fulltext,
        re.I,
    )
    if m:
        loc = m.group(1).strip()
        parts = [p.strip() for p in re.split(r",\s*", loc) if p.strip()]
        if len(parts) >= 2:
            out["City"] = parts[0]
            out["State"] = _expand_state(parts[-1])
        elif len(parts) == 1:
            out["City"] = parts[0]

    m = re.search(r"Registration:\s*([A-Za-z0-9]+)", fulltext, re.I)
    if m:
        out["N#"] = m.group(1).strip()

    m = re.search(r"Aircraft Make:\s*([^\n]+)", fulltext, re.I)
    if m:
        out["Make"] = m.group(1).strip().split()[0]

    m = re.search(r"Model/Series:\s*([^\n]+)", fulltext, re.I)
    if m:
        out["Model"] = m.group(1).strip()

    latlon = re.search(
        r"Latitude,?\s*Longitude:\s*([\-0-9.]+)\s*,\s*([\-0-9.]+)",
        fulltext,
        re.I,
    )
    if latlon:
        try:
            out["Latitude"] = float(latlon.group(1))
            out["Longitude "] = float(latlon.group(2))
        except ValueError:
            pass

    return out


def clean_text_nlp(text: Any) -> str:
    """Same normalization as 4_NLP.ipynb for model input."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    return text.strip()


def preprocess_fulltext_to_row(fulltext: str, ntsb_fallback: str = "UPLOAD-001") -> pd.Series:
    """
    Build one logical record from raw PDF text: sections, ProbableCause merge, meteo split, cleaning.
    """
    fulltext = (fulltext or "").strip()
    sec = _extract_sections(fulltext)
    row = {**parse_header_from_fulltext(fulltext), **sec}
    row.setdefault("NtsbNo", ntsb_fallback)
    row["fulltext"] = fulltext

    def gt(key, default=""):
        v = row.get(key)
        return str(v).strip() if v is not None and str(v).strip() else default

    base = gt("ProbableCause", "")
    if gt("Defining_Event_", ""):
        base += f" | Defining Event: {gt('Defining_Event_', '')}"
    if gt("Analysis", ""):
        base += f" | Analysis: {gt('Analysis', '')}"
    if gt("Probable_Cause_and_Findings", ""):
        base += f" | Probable Cause & Findings: {gt('Probable_Cause_and_Findings', '')}"
    row["ProbableCause"] = base

    meteo_key = "Meteorological_Information_and_Flight_Plan"
    meteo = row.get(meteo_key)
    meteo_dict = extract_meteo_info(meteo if isinstance(meteo, str) else "")
    for k, v in meteo_dict.items():
        row[k] = v

    s = pd.Series(row)
    s = _clean_meteo_row(s)
    df = pd.DataFrame([s])
    df["clean_text"] = df["fulltext"].apply(clean_text_nlp)

    # Defaults expected by encoding / NLP
    for col, val in [
        ("EventType", "ACC"),
        ("Country", "United States"),
        ("Mode", "Aviation"),
        ("HasSafetyRec", False),
        ("HighestInjuryLevel", "None"),
        ("FatalInjuryCount", 0.0),
        ("SeriousInjuryCount", 0.0),
        ("MinorInjuryCount", 0.0),
        ("OnboardInjuryCount", 0.0),
        ("OnGroundInjuryCount", 0.0),
        ("EngineType", "unknown"),
        ("Scheduled", "unknown"),
        ("FAR", "unknown"),
        ("AirCraftDamage", "None"),
        ("WeatherCondition", "None"),
        ("Operator", "Unkown"),
        ("AmateurBuilt", "false"),
        ("AirCraftCategory", "AIR"),
        ("City", "Unknown"),
        ("State", "Unknown"),
        ("Make", "Unknown"),
        ("Model", "Unknown"),
        ("AirportID", "Unknown"),
        ("Findings", "Unknown"),
        ("NumberOfEngines", "1"),
    ]:
        if col not in df.columns or pd.isna(df[col].iloc[0]) or str(df[col].iloc[0]).strip() == "":
            df[col] = val

    if "EventDate" in df.columns:
        df["EventDate"] = df["EventDate"].apply(clean_date)

    return df.iloc[0]
