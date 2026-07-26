"""
Tests for app.core.stylist.composer — the confidence-scoring formula and
the explanation-generation fallback path. The LLM explanation call is
mocked; testing whether the explanation text is *good* is a model-eval
concern, not something a unit test should assert on.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.llm.base import LLMResponse
from app.core.stylist.composer import compose_outfit
from app.core.stylist.nlu import StyleContext
from app.core.stylist.retrieval import RankedGarment
from app.models.garment import Garment


def _garment(category="top", color="black"):
    return Garment(
        filename="g.png",
        raw_image_path="raw/g.png",
        processed_image_path="processed/g.png",
        metadata_json={"category": category, "color": color},
    )


def _fake_llm_response(text="A clean, cohesive outfit for the occasion."):
    return LLMResponse(text=text, backend="fake", duration_seconds=0.1)


def test_compose_outfit_fills_all_slots_when_available():
    buckets = {
        "top": [RankedGarment(garment=_garment("top"), similarity=0.9)],
        "bottom": [RankedGarment(garment=_garment("bottom"), similarity=0.8)],
        "shoes": [RankedGarment(garment=_garment("shoes"), similarity=0.7)],
        "accessory": [RankedGarment(garment=_garment("accessory"), similarity=0.6)],
    }
    context = StyleContext(occasion="job interview")

    with patch("app.core.stylist.composer.get_backend_with_fallback") as mock_backend:
        mock_backend.return_value.run.return_value = _fake_llm_response()
        recommendation = compose_outfit(buckets, context)

    assert recommendation.top is not None
    assert recommendation.bottom is not None
    assert recommendation.shoes is not None
    assert len(recommendation.accessories) == 1


def test_compose_outfit_confidence_reflects_similarity_and_coverage():
    high_sim_buckets = {
        "top": [RankedGarment(garment=_garment("top"), similarity=1.0)],
        "bottom": [RankedGarment(garment=_garment("bottom"), similarity=1.0)],
        "shoes": [RankedGarment(garment=_garment("shoes"), similarity=1.0)],
        "accessory": [],
    }
    low_sim_buckets = {
        "top": [RankedGarment(garment=_garment("top"), similarity=0.1)],
        "bottom": [RankedGarment(garment=_garment("bottom"), similarity=0.1)],
        "shoes": [RankedGarment(garment=_garment("shoes"), similarity=0.1)],
        "accessory": [],
    }
    context = StyleContext(occasion="wedding")

    with patch("app.core.stylist.composer.get_backend_with_fallback") as mock_backend:
        mock_backend.return_value.run.return_value = _fake_llm_response()
        high = compose_outfit(high_sim_buckets, context)
        low = compose_outfit(low_sim_buckets, context)

    assert high.confidence > low.confidence
    assert 0.0 <= low.confidence <= 1.0
    assert 0.0 <= high.confidence <= 1.0


def test_compose_outfit_partial_coverage_scores_lower_than_full():
    full_buckets = {
        "top": [RankedGarment(garment=_garment("top"), similarity=0.8)],
        "bottom": [RankedGarment(garment=_garment("bottom"), similarity=0.8)],
        "shoes": [RankedGarment(garment=_garment("shoes"), similarity=0.8)],
        "accessory": [],
    }
    partial_buckets = {
        "top": [RankedGarment(garment=_garment("top"), similarity=0.8)],
        "bottom": [],
        "shoes": [],
        "accessory": [],
    }
    context = StyleContext(occasion="casual outing")

    with patch("app.core.stylist.composer.get_backend_with_fallback") as mock_backend:
        mock_backend.return_value.run.return_value = _fake_llm_response()
        full = compose_outfit(full_buckets, context)
        partial = compose_outfit(partial_buckets, context)

    assert full.confidence > partial.confidence


def test_compose_outfit_empty_buckets_returns_zero_items_no_llm_call():
    empty_buckets = {"top": [], "bottom": [], "shoes": [], "accessory": []}
    context = StyleContext(occasion="anything")

    with patch("app.core.stylist.composer.get_backend_with_fallback") as mock_backend:
        recommendation = compose_outfit(empty_buckets, context)

    assert recommendation.top is None
    assert recommendation.confidence == 0.0
    assert "couldn't find enough matching pieces" in recommendation.explanation
    mock_backend.assert_not_called()  # no point asking the LLM to explain nothing


def test_compose_outfit_explanation_falls_back_when_llm_fails():
    buckets = {
        "top": [RankedGarment(garment=_garment("top", "red"), similarity=0.9)],
        "bottom": [],
        "shoes": [],
        "accessory": [],
    }
    context = StyleContext(occasion="party")

    with patch("app.core.stylist.composer.get_backend_with_fallback", side_effect=RuntimeError("LLM down")):
        recommendation = compose_outfit(buckets, context)

    # Explanation generation failing shouldn't blow up the whole recommendation.
    assert recommendation.top is not None
    assert "Top:" in recommendation.explanation
