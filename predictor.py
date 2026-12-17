"""Inference, feature engineering, and micro-sponsorship engine for PawMatch v2."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE_PATHS = [
    BASE_DIR / "artifacts_v2" / "pawmatch_urgency_bundle_v2.joblib",
    BASE_DIR / "artifacts" / "pawmatch_urgency_bundle.joblib",
]

DEFAULT_ENSEMBLE_WEIGHTS = (0.2, 0.5, 0.3)  # (LGB, XGB, Ridge) from v2 10-fold CV


class OptimizedRounder:
    """Compatibility class so joblib bundles pickled from notebooks unpickle cleanly."""

    def __init__(self):
        self.coef_ = np.array([0.5, 1.5, 2.5, 3.5])

    def predict(self, X):
        return np.digitize(X, self.coef_)


def register_pickle_compat() -> None:
    """Register notebook-defined classes on __main__ before joblib.load."""
    main_mod = sys.modules.get("__main__")
    if main_mod is not None and not hasattr(main_mod, "OptimizedRounder"):
        setattr(main_mod, "OptimizedRounder", OptimizedRounder)

# Lightweight sentiment word lists used only when live user input has no precomputed Google NL JSON
_POS_WORDS = {
    "friendly", "sweet", "gentle", "playful", "loving", "calm", "healthy",
    "trained", "affectionate", "happy", "cute", "active", "obedient", "good",
}
_NEG_WORDS = {
    "injured", "sick", "abandoned", "rescued", "scared", "shy", "urgent",
    "stray", "skin", "blind", "disabled", "starving", "critical", "trauma",
}


@dataclass
class PredictionResult:
    pred_stay_score: float
    pred_speed_class: int
    urgency_score: float
    priority_band: str
    tiers: list[dict[str, Any]]
    tips: list[str]
    latency_ms: float
    mode: str  # "v2_ensemble" | "v1_lgb" | "heuristic_fallback"


def find_bundle_path() -> Path | None:
    """Return the first existing trained model bundle path, if available."""
    for candidate in DEFAULT_BUNDLE_PATHS:
        if candidate.exists():
            return candidate
    return None


def load_bundle(bundle_path: Path | None = None) -> tuple[dict[str, Any] | None, str]:
    """Load the serialized v2 (or v1) joblib bundle if present on disk."""
    path = bundle_path or find_bundle_path()
    if path is None or not path.exists():
        return None, "heuristic_fallback"
    register_pickle_compat()
    bundle = joblib.load(path)
    mode = "v2_ensemble" if "xgb" in bundle and "lgb" in bundle else "v1_lgb"
    return bundle, mode


def _estimate_live_sentiment(text: str) -> dict[str, float]:
    """Produce deterministic sentiment proxies for new live form inputs."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "sent_score": 0.0, "sent_mag": 0.0, "has_sent": 0,
            "n_sentences": 0, "sent_score_mean": 0.0, "sent_score_max": 0.0,
            "sent_score_min": 0.0, "sent_score_sum": 0.0, "sent_mag_mean": 0.0,
            "sent_mag_max": 0.0, "sent_mag_sum": 0.0, "n_entities": 0,
            "ent_salience_max": 0.0, "ent_salience_mean": 0.0, "ent_salience_sum": 0.0,
            "ent_sent_score_mean": 0.0, "ent_sent_score_max": 0.0,
            "ent_sent_mag_mean": 0.0, "ent_sent_mag_max": 0.0,
            "ent_type_PERSON": 0, "ent_type_LOCATION": 0, "ent_type_ORGANIZATION": 0,
            "ent_type_OTHER": 0, "ent_type_UNKNOWN": 0, "n_tokens": 0,
            "sentiment_score": 0.0, "sentiment_magnitude": 0.0, "has_sentiment": 0,
        }

    tokens = [w.strip(".,!?;:\"'()").lower() for w in cleaned.split() if w.strip()]
    pos_hits = sum(1 for w in tokens if w in _POS_WORDS)
    neg_hits = sum(1 for w in tokens if w in _NEG_WORDS)
    n_sents = max(1, cleaned.count(".") + cleaned.count("!") + cleaned.count("?"))
    score = float(np.clip((pos_hits - neg_hits) / max(len(tokens) ** 0.5, 1.0), -1.0, 1.0))
    mag = float(min(3.5, 0.2 * (pos_hits + neg_hits) + 0.1 * n_sents))

    return {
        "sent_score": score, "sent_mag": mag, "has_sent": 1,
        "n_sentences": n_sents, "sent_score_mean": score, "sent_score_max": max(score, 0.0),
        "sent_score_min": min(score, 0.0), "sent_score_sum": score * n_sents,
        "sent_mag_mean": mag / n_sents, "sent_mag_max": mag, "sent_mag_sum": mag,
        "n_entities": max(1, len(tokens) // 12),
        "ent_salience_max": 0.35, "ent_salience_mean": 0.18, "ent_salience_sum": 0.7,
        "ent_sent_score_mean": score, "ent_sent_score_max": max(score, 0.0),
        "ent_sent_mag_mean": mag / n_sents, "ent_sent_mag_max": mag,
        "ent_type_PERSON": 0, "ent_type_LOCATION": 0, "ent_type_ORGANIZATION": 0,
        "ent_type_OTHER": 1, "ent_type_UNKNOWN": 0, "n_tokens": len(tokens),
        "sentiment_score": score, "sentiment_magnitude": mag, "has_sentiment": 1,
    }


def _build_single_feature_row(pet: dict[str, Any], bundle: dict[str, Any]) -> pd.DataFrame:
    """Construct the exact aligned feature DataFrame expected by the v2/v1 bundle."""
    name_str = str(pet.get("Name") or "")
    desc_str = str(pet.get("Description") or "")
    age = int(np.clip(int(pet.get("Age", 12)), 0, 240))
    breed1 = int(pet.get("Breed1", 307))
    breed2 = int(pet.get("Breed2", 0))
    color1 = int(pet.get("Color1", 1))
    color2 = int(pet.get("Color2", 0))
    color3 = int(pet.get("Color3", 0))
    vaccinated = int(pet.get("Vaccinated", 2))
    dewormed = int(pet.get("Dewormed", 2))
    sterilized = int(pet.get("Sterilized", 2))
    health = int(pet.get("Health", 1))
    quantity = max(1, int(pet.get("Quantity", 1)))
    fee = max(0.0, float(pet.get("Fee", 0.0)))
    photo_amt = max(0, int(pet.get("PhotoAmt", 1)))
    video_amt = max(0, int(pet.get("VideoAmt", 0)))

    medical_need = (
        int(vaccinated != 1)
        + int(dewormed != 1)
        + int(sterilized != 1)
        + int(health > 1) * 2
    )

    row: dict[str, Any] = {
        "has_name": int(len(name_str.strip()) > 0),
        "has_description": int(len(desc_str.strip()) > 0),
        "name_len": len(name_str),
        "desc_char_len": len(desc_str),
        "desc_word_count": len(desc_str.split()),
        "desc_exclamation_cnt": desc_str.count("!"),
        "desc_upper_ratio": sum(1 for c in desc_str if c.isupper()) / max(len(desc_str), 1),
        "Type": int(pet.get("Type", 1)),
        "Age": age,
        "Age_log1p": float(np.log1p(age)),
        "Is_Baby_le3m": int(age <= 3),
        "Is_Senior_gt36m": int(age > 36),
        "Breed1": breed1,
        "Breed2": breed2,
        "Is_Purebred": int(breed2 == 0 and breed1 != 307),
        "Gender": int(pet.get("Gender", 1)),
        "Color1": color1,
        "Color2": color2,
        "Color3": color3,
        "Num_Colors": int(color1 > 0) + int(color2 > 0) + int(color3 > 0),
        "MaturitySize": int(pet.get("MaturitySize", 2)),
        "FurLength": int(pet.get("FurLength", 1)),
        "Vaccinated": vaccinated,
        "Dewormed": dewormed,
        "Sterilized": sterilized,
        "Health": health,
        "Medical_Need_Score": medical_need,
        "Quantity": quantity,
        "Fee": fee,
        "Has_Fee": int(fee > 0),
        "Fee_per_Pet": fee / quantity,
        "VideoAmt": video_amt,
        "PhotoAmt": photo_amt,
        "Has_Photos": int(photo_amt > 0),
        "State": int(pet.get("State", 41326)),
    }
    row.update(_estimate_live_sentiment(desc_str))

    # Frequency encoding (uses saved mappings if exported, otherwise neutral prior)
    freq_mappings = bundle.get("freq_mappings", {})
    for col in bundle.get("freq_cols", []):
        col_map = freq_mappings.get(col, {})
        row[f"{col}_freq"] = float(col_map.get(row[col], 50.0))

    # Target encoding (saved in v2 bundle)
    te_mappings = bundle.get("te_mappings", {})
    te_global = float(bundle.get("te_global_mean", 2.5))
    for col, mapping in te_mappings.items():
        val = mapping.get(row[col], te_global) if hasattr(mapping, "get") else te_global
        row[f"{col}_te"] = float(val) if pd.notna(val) else te_global

    # Text features: v2 tuple (tfidf_word, tfidf_char, svd) or v1 (tfidf, svd)
    if "text" in bundle:
        tfidf_word, tfidf_char, svd = bundle["text"]
        w_vec = tfidf_word.transform([desc_str])
        c_vec = tfidf_char.transform([desc_str])
        svd_vec = svd.transform(sparse.hstack([w_vec, c_vec]).tocsr())[0]
        for i, val in enumerate(svd_vec):
            row[f"text_svd_{i}"] = float(val)
    elif "tfidf" in bundle and "svd" in bundle:
        tfidf, svd = bundle["tfidf"], bundle["svd"]
        svd_vec = svd.transform(tfidf.transform([desc_str]))[0]
        for i, val in enumerate(svd_vec):
            row[f"tfidf_svd_{i}"] = float(val)

    # Align exact feature names & order to trained LightGBM model
    model_obj = bundle.get("lgb") or bundle.get("model")
    expected_cols = list(model_obj.feature_name_)
    aligned = {c: row.get(c, 0.0) for c in expected_cols}
    return pd.DataFrame([aligned], columns=expected_cols)


def _generate_tiers_and_tips(pet: dict[str, Any], pred_speed: float) -> tuple[float, str, list[dict[str, Any]], list[str]]:
    """Map predicted stay risk + pet profile into urgency score, micro-tiers, and rescuer tips."""
    age = int(pet.get("Age", 12))
    vaccinated = int(pet.get("Vaccinated", 2))
    dewormed = int(pet.get("Dewormed", 2))
    sterilized = int(pet.get("Sterilized", 2))
    health = int(pet.get("Health", 1))
    maturity = int(pet.get("MaturitySize", 2))
    photo_amt = int(pet.get("PhotoAmt", 1))
    name_str = str(pet.get("Name") or "").strip()
    desc_words = len(str(pet.get("Description") or "").split())

    medical_need = (
        int(vaccinated != 1)
        + int(dewormed != 1)
        + int(sterilized != 1)
        + int(health > 1) * 2
    )

    stay_pts = (pred_speed / 4.0) * 70.0
    med_pts = min(medical_need * 5.0, 20.0)
    age_pts = 10.0 if age > 36 else (4.0 if age > 12 else 0.0)
    urgency_score = round(float(min(stay_pts + med_pts + age_pts, 100.0)), 1)

    food_cost = 4 if maturity >= 3 else 3
    tiers: list[dict[str, Any]] = [
        {
            "id": "food_week",
            "title": "1 Week Shelter Food",
            "amount": float(food_cost),
            "impact": "Covers daily kibble & clean water for 7 days",
        }
    ]
    if vaccinated != 1 or dewormed != 1:
        tiers.append({
            "id": "vaccine_deworm",
            "title": "Vaccine & Deworming Boost",
            "amount": 8.0,
            "impact": "Funds core preventive shots & parasite treatment",
        })
    if sterilized != 1 and age >= 6:
        tiers.append({
            "id": "spay_neuter",
            "title": "Spay / Neuter Fund",
            "amount": 18.0,
            "impact": "Improves adoption readiness & prevents litter overflow",
        })
    if health > 1:
        tiers.append({
            "id": "vet_recovery",
            "title": "Vet Treatment & Recovery",
            "amount": 15.0,
            "impact": "Supports injury care, antibiotics & follow-up checkups",
        })
    if age > 36:
        tiers.append({
            "id": "senior_care",
            "title": "Senior Comfort & Joint Care",
            "amount": 12.0,
            "impact": "Provides senior diet supplements & soft bedding",
        })
    if len(tiers) == 1:
        tiers.append({
            "id": "monthly_bundle",
            "title": "Monthly Shelter Care Bundle",
            "amount": 10.0,
            "impact": "Supports food, litter & shelter utilities for 3 weeks",
        })

    tips: list[str] = []
    if photo_amt < 3:
        tips.append("Add 3+ bright, eye-level photos (listings with 0–2 photos stay longer).")
    if desc_words < 25:
        tips.append("Expand bio to 30+ words covering temperament, energy level, and house-training.")
    if not name_str:
        tips.append("Add a memorable pet name to build emotional connection.")
    if sterilized != 1 and age >= 6:
        tips.append("Highlight sterilization plans or sponsor goal—sterilized pets adopt faster.")
    if not tips:
        tips.append("Listing quality looks strong! Ready for donor matching.")

    band = "HIGH URGENCY" if urgency_score >= 68 else ("MEDIUM" if urgency_score >= 48 else "STANDARD")
    return urgency_score, band, tiers[:3], tips


def predict_pet(pet: dict[str, Any], bundle: dict[str, Any] | None, mode: str) -> PredictionResult:
    """Run CPU inference on a pet listing and generate sponsorship tiers + listing tips."""
    t0 = time.perf_counter()

    if bundle is not None and mode == "v2_ensemble":
        X_row = _build_single_feature_row(pet, bundle)
        weights = bundle.get("best_w", DEFAULT_ENSEMBLE_WEIGHTS)
        p_lgb = float(bundle["lgb"].predict(X_row)[0])
        p_xgb = float(bundle["xgb"].predict(X_row)[0])
        p_ridge = float(bundle["ridge"].predict(X_row)[0])
        pred_cont = float(np.clip(weights[0] * p_lgb + weights[1] * p_xgb + weights[2] * p_ridge, 0.0, 4.0))
        pred_cls = int(bundle["rounder"].predict(np.array([pred_cont]))[0])
    elif bundle is not None and mode == "v1_lgb":
        X_row = _build_single_feature_row(pet, bundle)
        pred_cont = float(np.clip(bundle["model"].predict(X_row)[0], 0.0, 4.0))
        pred_cls = int(bundle["rounder"].predict(np.array([pred_cont]))[0])
    else:
        # Transparent heuristic fallback ONLY when no .joblib artifact is present locally
        age = int(pet.get("Age", 12))
        photo_amt = int(pet.get("PhotoAmt", 1))
        breed1 = int(pet.get("Breed1", 307))
        health = int(pet.get("Health", 1))
        sterilized = int(pet.get("Sterilized", 2))
        desc_words = len(str(pet.get("Description") or "").split())

        score = 2.05
        score += 0.55 if age > 36 else (0.30 if age > 12 else -0.35)
        score += 0.35 if breed1 == 307 else -0.25
        score += 0.40 if photo_amt == 0 else (-0.20 if photo_amt >= 4 else 0.10)
        score += 0.35 if health > 1 else 0.0
        score += 0.20 if sterilized != 1 else -0.10
        score += 0.20 if desc_words < 15 else -0.10
        pred_cont = float(np.clip(score, 0.0, 4.0))
        pred_cls = int(np.clip(round(pred_cont), 0, 4))

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    urgency_score, band, tiers, tips = _generate_tiers_and_tips(pet, pred_cont)

    return PredictionResult(
        pred_stay_score=round(pred_cont, 2),
        pred_speed_class=pred_cls,
        urgency_score=urgency_score,
        priority_band=band,
        tiers=tiers,
        tips=tips,
        latency_ms=latency_ms,
        mode=mode,
    )
