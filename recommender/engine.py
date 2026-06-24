"""Recommendation engine combining content-based and collaborative filtering."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ITEM_TYPES = {
    "movie": "Movies",
    "fiction_book": "Fiction Books",
    "non_fiction_book": "Non-Fiction Books",
    "exam_book": "Exam Preparation Books",
    "education_book": "Education Books",
    "product": "Products",
}


def load_items() -> list[dict[str, Any]]:
    with open(DATA_DIR / "items.json", encoding="utf-8") as f:
        return json.load(f)


def load_ratings() -> list[dict[str, Any]]:
    with open(DATA_DIR / "ratings.json", encoding="utf-8") as f:
        return json.load(f)


def item_features(item: dict[str, Any]) -> set[str]:
    """Build a feature set from genres, tags, type, and description tokens."""
    tokens: set[str] = set()
    tokens.add(item["type"])
    tokens.update(g.lower() for g in item.get("genres", []))
    tokens.update(t.lower() for t in item.get("tags", []))
    for word in item.get("description", "").lower().split():
        cleaned = "".join(ch for ch in word if ch.isalnum())
        if len(cleaned) > 3:
            tokens.add(cleaned)
    return tokens


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    intersection = len(a & b)
    union = len(a | b)
    return intersection / union if union else 0.0


def content_based_recommendations(
    items: list[dict[str, Any]],
    preferences: list[str],
    liked_item_ids: list[int],
    exclude_ids: set[int] | None = None,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Recommend items similar to user preferences and liked items."""
    exclude_ids = exclude_ids or set()
    pref_tokens = {p.lower().strip() for p in preferences if p.strip()}

    liked_features: set[str] = set()
    for item in items:
        if item["id"] in liked_item_ids:
            liked_features.update(item_features(item))

    profile = pref_tokens | liked_features
    if not profile:
        return []

    scored: list[tuple[float, dict[str, Any]]] = []
    for item in items:
        if item["id"] in exclude_ids:
            continue
        features = item_features(item)
        pref_score = jaccard_similarity(profile, features)
        if liked_item_ids:
            liked_scores = [
                jaccard_similarity(item_features(items_by_id[i]), features)
                for i in liked_item_ids
                if i in items_by_id
            ]
            liked_score = max(liked_scores) if liked_scores else 0.0
            score = 0.6 * pref_score + 0.4 * liked_score
        else:
            score = pref_score

        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            **item,
            "score": round(score, 3),
            "method": "content-based",
            "reason": _content_reason(item, profile),
        }
        for score, item in scored[:top_n]
    ]


def _content_reason(item: dict[str, Any], profile: set[str]) -> str:
    overlap = profile & item_features(item)
    matched = sorted(overlap)[:3]
    if matched:
        return f"Matches your interests: {', '.join(matched)}"
    return "Similar to items you enjoy"


def build_user_item_matrix(
    ratings: list[dict[str, Any]],
) -> tuple[dict[str, dict[int, float]], dict[int, dict[str, float]]]:
    user_ratings: dict[str, dict[int, float]] = defaultdict(dict)
    item_ratings: dict[int, dict[str, float]] = defaultdict(dict)
    for row in ratings:
        user_ratings[row["user_id"]][row["item_id"]] = float(row["rating"])
        item_ratings[row["item_id"]][row["user_id"]] = float(row["rating"])
    return user_ratings, item_ratings


def cosine_similarity(vec_a: dict[Any, float], vec_b: dict[Any, float]) -> float:
    common_keys = set(vec_a) & set(vec_b)
    if not common_keys:
        return 0.0
    dot = sum(vec_a[k] * vec_b[k] for k in common_keys)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def collaborative_recommendations(
    items: list[dict[str, Any]],
    ratings: list[dict[str, Any]],
    user_ratings: dict[int, float],
    exclude_ids: set[int] | None = None,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """User-based collaborative filtering from current session ratings."""
    exclude_ids = exclude_ids or set()
    if not user_ratings:
        return []

    user_item, _ = build_user_item_matrix(ratings)

    neighbor_scores: list[tuple[float, str, dict[int, float]]] = []
    for other_user, other_ratings in user_item.items():
        sim = cosine_similarity(
            {str(k): v for k, v in user_ratings.items()},
            {str(k): v for k, v in other_ratings.items()},
        )
        if sim > 0:
            neighbor_scores.append((sim, other_user, other_ratings))

    neighbor_scores.sort(key=lambda x: x[0], reverse=True)
    neighbors = neighbor_scores[:5]

    if not neighbors:
        return []

    candidate_scores: dict[int, float] = defaultdict(float)
    candidate_weights: dict[int, float] = defaultdict(float)

    for sim, _, other_ratings in neighbors:
        for item_id, rating in other_ratings.items():
            if item_id in user_ratings or item_id in exclude_ids:
                continue
            if rating >= 4:
                candidate_scores[item_id] += sim * rating
                candidate_weights[item_id] += sim

    ranked: list[tuple[float, dict[str, Any]]] = []
    items_by_id_local = {item["id"]: item for item in items}
    for item_id, total in candidate_scores.items():
        weight = candidate_weights[item_id]
        if weight <= 0 or item_id not in items_by_id_local:
            continue
        ranked.append((total / weight, items_by_id_local[item_id]))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            **item,
            "score": round(min(score / 5, 1.0), 3),
            "method": "collaborative",
            "reason": "Users with similar tastes also liked this",
        }
        for score, item in ranked[:top_n]
    ]


def hybrid_recommendations(
    items: list[dict[str, Any]],
    ratings: list[dict[str, Any]],
    preferences: list[str],
    user_ratings: dict[int, float],
    liked_item_ids: list[int] | None = None,
    preferred_types: list[str] | None = None,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Blend content-based and collaborative scores."""
    liked_item_ids = liked_item_ids or [i for i, r in user_ratings.items() if r >= 4]
    preferred_types = preferred_types or []

    content = content_based_recommendations(
        items,
        preferences,
        liked_item_ids,
        exclude_ids=set(user_ratings.keys()),
        top_n=top_n * 2,
    )
    collab = collaborative_recommendations(
        items,
        ratings,
        user_ratings,
        exclude_ids=set(user_ratings.keys()),
        top_n=top_n * 2,
    )

    combined: dict[int, dict[str, Any]] = {}

    for rec in content:
        item_id = rec["id"]
        type_boost = 0.1 if rec["type"] in preferred_types else 0.0
        combined[item_id] = {
            **rec,
            "content_score": rec["score"],
            "collab_score": 0.0,
            "score": rec["score"] * 0.55 + type_boost,
            "method": "hybrid",
        }

    for rec in collab:
        item_id = rec["id"]
        type_boost = 0.1 if rec["type"] in preferred_types else 0.0
        if item_id in combined:
            combined[item_id]["collab_score"] = rec["score"]
            combined[item_id]["score"] = (
                combined[item_id]["content_score"] * 0.55
                + rec["score"] * 0.45
                + type_boost
            )
            combined[item_id]["reason"] = (
                f"{combined[item_id]['reason']}; also popular with similar users"
            )
        else:
            combined[item_id] = {
                **rec,
                "content_score": 0.0,
                "collab_score": rec["score"],
                "score": rec["score"] * 0.45 + type_boost,
                "method": "hybrid",
            }

    ranked = sorted(combined.values(), key=lambda x: x["score"], reverse=True)
    for rec in ranked:
        rec["score"] = round(rec["score"], 3)
    return ranked[:top_n]


def get_catalog_summary(items: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for item in items:
        counts[item["type"]] += 1
    return dict(counts)


def get_all_genres(items: list[dict[str, Any]]) -> list[str]:
    genres: set[str] = set()
    for item in items:
        genres.update(item.get("genres", []))
    return sorted(genres)


items_cache = load_items()
ratings_cache = load_ratings()
items_by_id = {item["id"]: item for item in items_cache}
