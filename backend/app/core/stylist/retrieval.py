"""
Retrieval: turns a `StyleContext` into candidate garments per outfit slot
(top / bottom / shoes / accessory), using the existing catalog and its
pgvector embeddings — the same semantic-search approach already used in
`app.api.v1.endpoints.ingestion.list_garments`. The stylist never invents an
item; every candidate is a real `Garment` row already in the database.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.embeddings import embedding_service
from app.core.stylist.nlu import StyleContext
from app.models.garment import Garment

# Maps the free-text `category` tag (as produced by extract_metadata_task's
# Gemini captioning) onto the four outfit slots. Extend as your catalog's
# category vocabulary grows — this is a simple substring match, deliberately
# not an exhaustive enum, since captioned categories vary in phrasing.
SLOT_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "top": ["top", "shirt", "blouse", "t-shirt", "tee", "sweater", "hoodie", "jacket", "blazer", "dress", "coat"],
    "bottom": ["bottom", "pant", "trouser", "jean", "skirt", "short", "legging"],
    "shoes": ["shoe", "sneaker", "boot", "heel", "sandal", "loafer"],
    "accessory": ["accessory", "bag", "belt", "scarf", "hat", "jewelry", "watch", "sunglasses"],
}


@dataclass
class RankedGarment:
    garment: Garment
    similarity: Optional[float]  # None when there was no query text to rank against


def _category_of(garment: Garment) -> Optional[str]:
    if not garment.metadata_json:
        return None
    category = (garment.metadata_json.get("category") or "").strip().lower()
    return category or None


def _slot_for_category(category: Optional[str]) -> Optional[str]:
    if not category:
        return None
    for slot, keywords in SLOT_CATEGORY_KEYWORDS.items():
        if any(keyword in category for keyword in keywords):
            return slot
    return None


def candidates_by_slot(
    db: Session,
    context: StyleContext,
    *,
    per_slot_limit: int = 5,
    pool_size: int = 200,
    exclude_garment_ids: Optional[set] = None,
) -> Dict[str, List[RankedGarment]]:
    """
    Returns up to `per_slot_limit` candidate garments per slot
    ("top", "bottom", "shoes", "accessory"), ranked by embedding similarity
    to the style context. Only processed garments (background removed) are
    considered — matches what's actually usable for a try-on.

    `exclude_garment_ids`, if given, skips those garments entirely — used by
    engine.py to steer away from repeating the immediately preceding
    recommendation (this is what "use previous outfit history" means at the
    retrieval level; NLU also gets recent chat turns for conversational
    context, which is a separate use of history).
    """
    exclude_garment_ids = exclude_garment_ids or set()
    query_text = context.to_search_text()
    query_embedding = embedding_service.generate_embedding(query_text) if query_text else None

    if query_embedding:
        rows = (
            db.query(Garment, Garment.embedding.l2_distance(query_embedding).label("distance"))
            .filter(Garment.processed_image_path.isnot(None))
            .order_by("distance")
            .limit(pool_size)
            .all()
        )
    else:
        # No usable query text (e.g. a message with no extractable style
        # signal) — fall back to recency rather than failing outright.
        rows = [
            (g, None)
            for g in db.query(Garment)
            .filter(Garment.processed_image_path.isnot(None))
            .order_by(Garment.created_at.desc())
            .limit(pool_size)
            .all()
        ]

    buckets: Dict[str, List[RankedGarment]] = {"top": [], "bottom": [], "shoes": [], "accessory": []}
    for garment, distance in rows:
        if garment.id in exclude_garment_ids:
            continue
        slot = _slot_for_category(_category_of(garment))
        if not slot or len(buckets[slot]) >= per_slot_limit:
            continue
        similarity = None if distance is None else _l2_distance_to_similarity(float(distance))
        buckets[slot].append(RankedGarment(garment=garment, similarity=similarity))

    return buckets


def _l2_distance_to_similarity(distance: float) -> float:
    """Convert pgvector L2 distance to cosine similarity, valid because
    embedding_service normalizes embeddings (normalize_embeddings=True): for
    unit vectors, ||a-b||^2 = 2 - 2*cos_sim, so cos_sim = 1 - distance^2/2."""
    similarity = 1.0 - (distance ** 2) / 2.0
    return max(0.0, min(1.0, similarity))
