"""
Assign new narrative to nearest historical cluster by embedding cosine similarity.
Uses 6_clustering.py-style outcome stripping + same MiniLM model; no HDBSCAN refit.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ntsb_site_pipeline.config import EMBEDDING_MODEL_NAME, OUTPUT_DIR, STATE_TO_SLUG


def strip_outcome_language(text: str) -> str:
    patterns = [
        r"\bfatal(?:ity|ities)?\b",
        r"\binjur(?:y|ies|ed)\b",
        r"\bdamage(?:d)?\b",
        r"\bcrash(?:ed|es)?\b",
        r"\bdestroy(?:ed|s)?\b",
    ]
    rx = re.compile("|".join(patterns), flags=re.IGNORECASE)
    if not isinstance(text, str):
        return ""
    cleaned = rx.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _slug_state(state_name: str) -> str:
    if not state_name or not str(state_name).strip():
        return "california"
    key = str(state_name).strip().lower()
    return STATE_TO_SLUG.get(key, key.replace(" ", "_"))


def _parse_gpt_label(rationale: str) -> Tuple[str, str]:
    if not isinstance(rationale, str):
        return "", ""
    m = re.search(r"```json\s*(\{.*?\})\s*```", rationale, re.DOTALL)
    if not m:
        return "", ""
    try:
        obj = json.loads(m.group(1))
        return str(obj.get("cluster_label", "")), str(obj.get("theme_label", ""))
    except json.JSONDecodeError:
        return "", ""


class ClusterIndex:
    """Per-state cached embeddings for nearest-cluster assignment."""

    def __init__(self) -> None:
        self._encoder = None
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[int, Tuple[str, str]]]] = {}

    def _encoder_model(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return self._encoder

    def _load_state(self, state_slug: str) -> None:
        if state_slug in self._cache:
            return
        state_dir = OUTPUT_DIR / state_slug
        csv_path = state_dir / "clustered_records.csv"
        labels_path = state_dir / "gpt_cluster_labels.csv"
        if not csv_path.is_file():
            self._cache[state_slug] = (
                np.zeros((0, 384), dtype=np.float32),
                np.array([], dtype=np.int64),
                {},
            )
            return

        df = pd.read_csv(csv_path)
        text_col = "text_stripped" if "text_stripped" in df.columns else "clean_text"
        if text_col not in df.columns:
            text_col = "fulltext"
        mask = df["cluster_id"] >= 0
        df = df.loc[mask]
        texts = df[text_col].fillna("").astype(str).tolist()
        if not texts:
            self._cache[state_slug] = (
                np.zeros((0, 384), dtype=np.float32),
                np.array([], dtype=np.int64),
                {},
            )
            return

        model = self._encoder_model()
        emb = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        cids = df["cluster_id"].astype(int).values

        label_map: Dict[int, Tuple[str, str]] = {}
        if labels_path.is_file():
            lab = pd.read_csv(labels_path)
            for _, r in lab.iterrows():
                cid = int(r["cluster_id"])
                cl, tl = _parse_gpt_label(str(r.get("rationale", "")))
                if not cl and "cluster_label" in r:
                    cl = str(r["cluster_label"])
                if not tl and "theme_label" in r:
                    tl = str(r["theme_label"])
                label_map[cid] = (cl, tl)

        self._cache[state_slug] = (emb.astype(np.float32), cids, label_map)

    def nearest_cluster(self, narrative_stripped: str, state_name: str) -> Dict[str, Any]:
        slug = _slug_state(state_name)
        self._load_state(slug)
        emb_ref, cids, label_map = self._cache[slug]

        if emb_ref.shape[0] == 0:
            for fallback in ("california", "florida", "alaska", "oregon", "kansas"):
                self._load_state(fallback)
                er, cc, lm = self._cache[fallback]
                if er.shape[0] > 0:
                    slug = fallback
                    emb_ref, cids, label_map = er, cc, lm
                    break

        if emb_ref.shape[0] == 0 or not narrative_stripped.strip():
            return {
                "state_slug": slug,
                "cluster_id": None,
                "similarity": None,
                "cluster_label": "",
                "theme_label": "",
                "note": "No reference clusters for this state or empty text.",
            }

        model = self._encoder_model()
        q = model.encode(
            [narrative_stripped],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0].astype(np.float32)

        sims = emb_ref @ q
        j = int(np.argmax(sims))
        cid = int(cids[j])
        sim = float(sims[j])
        cl, tl = label_map.get(cid, ("", ""))
        return {
            "state_slug": slug,
            "cluster_id": cid,
            "similarity": round(sim, 6),
            "cluster_label": cl,
            "theme_label": tl,
            "reference_ntsb_hint": "Nearest neighbor among existing clustered_records for this state.",
        }


_index: Optional[ClusterIndex] = None


def get_cluster_index() -> ClusterIndex:
    global _index
    if _index is None:
        _index = ClusterIndex()
    return _index
