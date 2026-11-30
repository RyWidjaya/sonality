"""
backend/reccobeats.py: Live ReccoBeats API Client & Online ML Inference
==============================================================================
Replaces static CSV track lookups with live ReccoBeats API calls while
preserving 100% mathematical parity with Sonality's trained Scikit-Learn
pipeline (PowerTransformer -> 1D PCA Intensity -> KMeans -> 2D PCA).
"""

import re
import requests
import pandas as pd

RECCOBEATS_BASE = "https://api.reccobeats.com/v1"
SPOTIFY_ID_RE = re.compile(r"open\.spotify\.com/track/([A-Za-z0-9]{22})")

_session = requests.Session()
_session.headers.update({"Accept": "application/json"})

RAW_FEATURE_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]


def _extract_track_id(item: dict) -> str:
    """Prefer the 22-char Spotify ID from href (enables album art); fall back to ReccoBeats UUID."""
    href = item.get("href") or ""
    m = SPOTIFY_ID_RE.search(href)
    return m.group(1) if m else str(item.get("id", ""))


def _parse_track_meta(item: dict) -> dict:
    """Normalize a ReccoBeats track object into Sonality's track schema."""
    artists_list = item.get("artists") or []
    artists = ", ".join(a.get("name", "") for a in artists_list if a.get("name")) or "Unknown Artist"
    album = item.get("album") or {}
    return {
        "track_id": _extract_track_id(item),
        "_rb_id": str(item.get("id", "")),
        "track_name": str(item.get("trackTitle") or item.get("name") or "Unknown Track"),
        "artists": artists,
        "album_name": str(album.get("name") or ""),
        "track_genre": "reccobeats-live",
        "popularity": float(item.get("popularity") or 0.0),
    }


def score_audio_features(df_raw: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """
    Apply the frozen Scikit-Learn inference pipeline to raw 9-feature tracks.

    Pipeline order (zero train-serve skew):
      1. Yeo-Johnson PowerTransformer + StandardScaler (9 raw features)
      2. 1D PCA Intensity projection (energy, loudness, acousticness)
      3. 7-cluster KMeans prediction (6 scaled traits + intensity)
      4. 2D PCA projection (pca_x, pca_y for Sound Map)
    """
    if df_raw.empty:
        return df_raw

    pt = artifacts["power_transformer"]
    pca_int = artifacts["pca_intensity"]
    km = artifacts["kmeans"]
    pca_2d = artifacts["pca_2d"]
    personas = (artifacts.get("metadata") or {}).get("personas", {})

    pt_cols = list(pt.feature_names_in_)
    int_cols = list(pca_int.feature_names_in_)
    km_cols = list(km.feature_names_in_)

    scaled_9 = pd.DataFrame(pt.transform(df_raw[pt_cols]), columns=pt_cols, index=df_raw.index)
    intensity = pca_int.transform(scaled_9[int_cols]).ravel()

    x_7 = scaled_9[["danceability", "speechiness", "instrumentalness", "liveness", "valence", "tempo"]].copy()
    x_7["intensity"] = intensity
    x_7 = x_7[km_cols]

    clusters = km.predict(x_7)
    coords_2d = pca_2d.transform(x_7)

    out = df_raw.copy()
    for col in ["danceability", "speechiness", "instrumentalness", "liveness", "valence", "tempo"]:
        out[f"scaled_{col}"] = scaled_9[col].values
    out["intensity"] = intensity
    out["scaled_intensity"] = intensity
    out["cluster"] = clusters
    out["persona"] = [personas.get(str(c), f"Cluster {c}") for c in clusters]
    out["pca_x"] = coords_2d[:, 0]
    out["pca_y"] = coords_2d[:, 1]
    return out


def _fetch_audio_features_batch(rb_ids: list[str], timeout: float = 5.0) -> dict[str, dict]:
    """Batch-fetch raw audio features from ReccoBeats keyed by ReccoBeats UUID and Spotify ID."""
    if not rb_ids:
        return {}
    features_by_id: dict[str, dict] = {}
    # Batch in chunks of 40 to stay well within URL length limits
    for i in range(0, len(rb_ids), 40):
        chunk = rb_ids[i : i + 40]
        resp = _session.get(
            f"{RECCOBEATS_BASE}/audio-features",
            params={"ids": ",".join(chunk)},
            timeout=timeout,
        )
        if resp.status_code != 200:
            continue
        for feat in resp.json().get("content", []):
            if not all(feat.get(c) is not None for c in RAW_FEATURE_COLS):
                continue
            rb_id = str(feat.get("id", ""))
            sp_id = _extract_track_id(feat)
            if rb_id:
                features_by_id[rb_id] = feat
            if sp_id:
                features_by_id[sp_id] = feat
    return features_by_id


def search_tracks_live(query: str, limit: int, artifacts: dict) -> list[dict]:
    """
    Search ReccoBeats live, batch-fetch audio features, score personas on-the-fly,
    and cache scored rows for instant /api/taste-profile inference.
    """
    resp = _session.get(
        f"{RECCOBEATS_BASE}/track/search",
        params={"searchText": query.strip(), "size": min(max(limit, 1), 50)},
        timeout=5.0,
    )
    resp.raise_for_status()
    items = resp.json().get("content", [])
    if not items:
        return []

    parsed = [_parse_track_meta(item) for item in items]
    rb_ids = [p["_rb_id"] for p in parsed if p["_rb_id"]]
    feats_map = _fetch_audio_features_batch(rb_ids)

    rows = []
    seen_keys = set()
    for meta in parsed:
        feat = feats_map.get(meta["_rb_id"]) or feats_map.get(meta["track_id"])
        if not feat:
            continue
        dedup_key = f"{meta['track_name'].strip().lower()}:::{meta['artists'].strip().lower()}"
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        row = {**meta}
        for col in RAW_FEATURE_COLS:
            row[col] = float(feat[col])
        rows.append(row)

    if not rows:
        return []

    scored = score_audio_features(pd.DataFrame(rows), artifacts)

    # Cache scored track dicts so /api/taste-profile is instant
    cache = artifacts.setdefault("reccobeats_cache", {})
    for rec in scored.to_dict(orient="records"):
        cache[rec["track_id"]] = rec

    # Rank exact title matches first, then popularity descending
    kw = query.strip().lower()
    scored["_exact"] = (scored["track_name"].str.lower().str.strip() == kw).astype(int)
    scored = scored.sort_values(by=["_exact", "popularity"], ascending=[False, False]).head(limit)

    search_cols = ["track_id", "track_name", "artists", "album_name", "track_genre", "persona"]
    return scored[search_cols].to_dict(orient="records")


def resolve_tracks_live(track_ids: list[str], artifacts: dict) -> pd.DataFrame:
    """
    Resolve a list of track_ids into a scored DataFrame using cache -> ReccoBeats batch API
    -> local reference catalog fallback (if an ID came from the static dataset).
    """
    cache = artifacts.setdefault("reccobeats_cache", {})
    resolved_rows = []
    missing_ids = []

    for tid in track_ids:
        if tid in cache:
            resolved_rows.append(cache[tid])
        else:
            missing_ids.append(tid)

    if missing_ids:
        try:
            meta_resp = _session.get(
                f"{RECCOBEATS_BASE}/track",
                params={"ids": ",".join(missing_ids)},
                timeout=5.0,
            )
            if meta_resp.status_code == 200:
                items = meta_resp.json().get("content", [])
                parsed = [_parse_track_meta(item) for item in items]
                feats_map = _fetch_audio_features_batch([p["_rb_id"] for p in parsed if p["_rb_id"]])
                api_rows = []
                for meta in parsed:
                    feat = feats_map.get(meta["_rb_id"]) or feats_map.get(meta["track_id"])
                    if feat:
                        row = {**meta, **{c: float(feat[c]) for c in RAW_FEATURE_COLS}}
                        api_rows.append(row)
                if api_rows:
                    scored_api = score_audio_features(pd.DataFrame(api_rows), artifacts)
                    for rec in scored_api.to_dict(orient="records"):
                        cache[rec["track_id"]] = rec
                        resolved_rows.append(rec)
        except Exception:
            pass

    # Final fallback to reference catalog for any IDs not resolved via ReccoBeats
    found_ids = {r["track_id"] for r in resolved_rows}
    still_missing = [tid for tid in track_ids if tid not in found_ids]
    if still_missing and "data" in artifacts:
        ref_df = artifacts["data"]
        fallback = ref_df[ref_df["track_id"].isin(still_missing)]
        if not fallback.empty:
            resolved_rows.extend(fallback.to_dict(orient="records"))

    return pd.DataFrame(resolved_rows) if resolved_rows else pd.DataFrame()
