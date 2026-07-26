"""
Tests for app.core.stylist.retrieval's pure logic: category-to-slot
mapping and the L2-distance-to-cosine-similarity conversion. The DB-query
half of candidates_by_slot needs a live pgvector-backed Postgres to test
meaningfully (SQLAlchemy's `Garment.embedding.l2_distance(...)` compiles to
a pgvector-specific operator no in-memory fake can execute) — that's
covered by manual/integration testing against the real dev DB, not here.
"""
from __future__ import annotations

import math

from app.core.stylist.retrieval import _category_of, _l2_distance_to_similarity, _slot_for_category
from app.models.garment import Garment


def _garment_with_category(category):
    return Garment(filename="x.png", raw_image_path="raw/x.png", metadata_json={"category": category})


def test_category_of_reads_from_metadata_json():
    assert _category_of(_garment_with_category("Blue Denim Jacket")) == "blue denim jacket"


def test_category_of_handles_missing_metadata():
    garment = Garment(filename="x.png", raw_image_path="raw/x.png", metadata_json=None)
    assert _category_of(garment) is None


def test_slot_for_category_matches_keywords_case_insensitively():
    assert _slot_for_category("blue denim jacket") == "top"
    assert _slot_for_category("skinny jeans") == "bottom"
    assert _slot_for_category("leather sneakers") == "shoes"
    assert _slot_for_category("wool scarf") == "accessory"


def test_slot_for_category_returns_none_for_unrecognized_or_missing():
    assert _slot_for_category("something unrelated") is None
    assert _slot_for_category(None) is None


def test_l2_distance_zero_means_identical_embeddings():
    # Identical unit vectors -> L2 distance 0 -> cosine similarity 1.0
    assert _l2_distance_to_similarity(0.0) == 1.0


def test_l2_distance_max_means_opposite_embeddings():
    # Maximum L2 distance between unit vectors is 2 (cos_sim = -1) -> clamped to 0.0
    assert _l2_distance_to_similarity(2.0) == 0.0


def test_l2_distance_similarity_matches_formula():
    distance = 1.0
    expected = 1.0 - (distance ** 2) / 2.0  # 0.5
    assert math.isclose(_l2_distance_to_similarity(distance), expected)


def test_l2_distance_similarity_never_exceeds_bounds():
    # Distances beyond the theoretical [0, 2] range (shouldn't happen with
    # normalized embeddings, but shouldn't produce out-of-range output either)
    assert _l2_distance_to_similarity(5.0) == 0.0
