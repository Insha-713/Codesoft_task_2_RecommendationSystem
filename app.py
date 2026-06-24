"""Web app for the recommendation system."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from recommender.engine import (
    ITEM_TYPES,
    content_based_recommendations,
    collaborative_recommendations,
    get_all_genres,
    get_catalog_summary,
    hybrid_recommendations,
    items_cache,
    ratings_cache,
)

app = Flask(__name__)
SESSION_FILE = Path(__file__).resolve().parent / "data" / "session.json"


def load_session() -> dict:
    if SESSION_FILE.exists():
        with open(SESSION_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"preferences": [], "preferred_types": [], "ratings": {}}


def save_session(session: dict) -> None:
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump(session, f, indent=2)


def parse_ratings(raw_ratings: dict) -> dict[int, float]:
    parsed: dict[int, float] = {}
    for key, value in raw_ratings.items():
        try:
            rating = float(value)
        except (TypeError, ValueError):
            continue
        if 1 <= rating <= 5:
            parsed[int(key)] = rating
    return parsed


@app.route("/")
def index():
    session = load_session()
    return render_template(
        "index.html",
        items=items_cache,
        item_types=ITEM_TYPES,
        genres=get_all_genres(items_cache),
        catalog=get_catalog_summary(items_cache),
        session=session,
    )


@app.route("/api/recommend", methods=["POST"])
def recommend():
    payload = request.get_json(force=True)
    preferences = payload.get("preferences", [])
    preferred_types = payload.get("preferred_types", [])
    ratings = parse_ratings(payload.get("ratings", {}))
    method = payload.get("method", "hybrid")
    top_n = min(int(payload.get("top_n", 8)), 20)

    session = {
        "preferences": preferences,
        "preferred_types": preferred_types,
        "ratings": {str(k): v for k, v in ratings.items()},
    }
    save_session(session)

    liked_ids = [i for i, r in ratings.items() if r >= 4]

    if method == "content":
        results = content_based_recommendations(
            items_cache,
            preferences,
            liked_ids,
            exclude_ids=set(ratings.keys()),
            top_n=top_n,
        )
    elif method == "collaborative":
        results = collaborative_recommendations(
            items_cache,
            ratings_cache,
            ratings,
            exclude_ids=set(ratings.keys()),
            top_n=top_n,
        )
    else:
        results = hybrid_recommendations(
            items_cache,
            ratings_cache,
            preferences,
            ratings,
            liked_item_ids=liked_ids,
            preferred_types=preferred_types,
            top_n=top_n,
        )

    for rec in results:
        rec["type_label"] = ITEM_TYPES.get(rec["type"], rec["type"])

    return jsonify({"recommendations": results, "count": len(results)})


@app.route("/api/items")
def items():
    item_type = request.args.get("type")
    filtered = items_cache
    if item_type:
        filtered = [i for i in items_cache if i["type"] == item_type]
    for item in filtered:
        item["type_label"] = ITEM_TYPES.get(item["type"], item["type"])
    return jsonify(filtered)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
