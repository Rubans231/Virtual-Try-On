"""
Outfit composition: turns per-slot candidate garments into one recommended
outfit with an overall confidence score, then asks the LLM to explain the
choice in natural language — grounded in the actual selected items'
metadata, so it can't describe garments that aren't what was picked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.core.llm.base import Message
from app.core.llm.registry import get_backend_with_fallback
from app.core.stylist.nlu import StyleContext
from app.core.stylist.retrieval import RankedGarment
from app.models.garment import Garment

_EXPLAIN_SYSTEM_PROMPT = """You are a friendly, concise fashion stylist. You've already picked out an
outfit from the user's available wardrobe for their request. Explain in 2-4 sentences why this
combination works for what they asked for. Reference the specific pieces by their description and
the occasion/style they mentioned. Do not invent details about the items beyond what's given. Do not
mention confidence scores, and do not mention that you are an AI."""


@dataclass
class OutfitRecommendation:
    top: Optional[Garment] = None
    bottom: Optional[Garment] = None
    shoes: Optional[Garment] = None
    accessories: List[Garment] = field(default_factory=list)
    confidence: float = 0.0
    explanation: str = ""
    context: Optional[StyleContext] = None


def _describe(garment: Garment) -> str:
    meta = garment.metadata_json or {}
    bits = [meta.get("color"), meta.get("pattern"), meta.get("category")]
    described = " ".join(b for b in bits if b)
    return described or garment.filename


def compose_outfit(
    buckets: Dict[str, List[RankedGarment]], context: StyleContext, *, max_accessories: int = 2
) -> OutfitRecommendation:
    top = buckets["top"][0] if buckets["top"] else None
    bottom = buckets["bottom"][0] if buckets["bottom"] else None
    shoes = buckets["shoes"][0] if buckets["shoes"] else None
    accessories = buckets["accessory"][:max_accessories]

    core_slots = [top, bottom, shoes]
    slots_filled_ratio = sum(1 for s in core_slots if s is not None) / 3.0

    ranked_picks = [s for s in core_slots + accessories if s is not None]
    if not ranked_picks:
        # Nothing matched at all — confidence is 0, full stop. Don't let the
        # "no query text" neutral-similarity fallback below turn "we found
        # nothing" into a misleadingly nonzero score.
        avg_similarity = 0.0
    else:
        similarities = [rg.similarity for rg in ranked_picks if rg.similarity is not None]
        # 0.5 is a neutral midpoint specifically for "we found items but had
        # no query text to rank them against" (e.g. "surprise me") — not for
        # "we found nothing," which is handled above.
        avg_similarity = sum(similarities) / len(similarities) if similarities else 0.5

    confidence = round(min(1.0, max(0.0, 0.5 * slots_filled_ratio + 0.5 * avg_similarity)), 2)

    recommendation = OutfitRecommendation(
        top=top.garment if top else None,
        bottom=bottom.garment if bottom else None,
        shoes=shoes.garment if shoes else None,
        accessories=[rg.garment for rg in accessories],
        confidence=confidence,
        context=context,
    )
    recommendation.explanation = _generate_explanation(recommendation, context)
    return recommendation


def _generate_explanation(recommendation: OutfitRecommendation, context: StyleContext) -> str:
    pieces: List[str] = []
    if recommendation.top:
        pieces.append(f"Top: {_describe(recommendation.top)}")
    if recommendation.bottom:
        pieces.append(f"Bottom: {_describe(recommendation.bottom)}")
    if recommendation.shoes:
        pieces.append(f"Shoes: {_describe(recommendation.shoes)}")
    for acc in recommendation.accessories:
        pieces.append(f"Accessory: {_describe(acc)}")

    if not pieces:
        return (
            "I couldn't find enough matching pieces in the current catalog for this request — "
            "try uploading a few more items, or broadening what you're looking for."
        )

    request_summary = context.to_search_text() or "your request"
    user_message = f"Request context: {request_summary}\nSelected pieces:\n" + "\n".join(pieces)

    try:
        backend = get_backend_with_fallback()
        messages: List[Message] = [
            {"role": "system", "content": _EXPLAIN_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        response = backend.run(messages, temperature=0.5, max_tokens=200)
        return response.text.strip()
    except Exception:
        # Explanation generation failing shouldn't fail the whole
        # recommendation — the user still gets a usable, if plainer, answer.
        return "Here's an outfit that matches what you're looking for: " + "; ".join(pieces)
