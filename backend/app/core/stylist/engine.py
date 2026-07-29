"""
Top-level orchestration for a single stylist conversation turn: NLU ->
retrieval -> composition -> persistence. This is what the API endpoint
calls; kept separate from the endpoint itself so it's unit-testable without
spinning up FastAPI.
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.stylist import history, retrieval
from app.core.stylist.composer import OutfitRecommendation, compose_outfit
from app.core.stylist.nlu import extract_style_context
from app.models.outfit import Outfit

#: How many of the immediately preceding outfit's picks to avoid repeating.
#: Only the single most recent outfit — older history still informs the
#: LLM's conversational context via recent_messages, but shouldn't
#: permanently blacklist an item the user might genuinely want again.
NON_REPEAT_WINDOW = 1


@dataclass
class StylistTurnResult:
    reply: str
    recommendation: OutfitRecommendation
    outfit_record: Outfit


def _recent_pick_ids(db: Session, session_id: str) -> set:
    import uuid

    ids = set()
    for outfit in history.recent_outfits(db, session_id, limit=NON_REPEAT_WINDOW):
        for garment_id in (outfit.top_garment_id, outfit.bottom_garment_id, outfit.shoes_garment_id):
            if garment_id:
                ids.add(garment_id)
        for acc_id in outfit.accessory_garment_ids or []:
            # accessory_garment_ids is stored as a JSONB list of strings
            # (see history.save_outfit) — parse to UUID so it compares equal
            # to Garment.id (a UUID column) in retrieval's exclude check.
            try:
                ids.add(uuid.UUID(acc_id))
            except (ValueError, AttributeError):
                continue
    return ids


def handle_message(db: Session, session_id: str, message: str) -> StylistTurnResult:
    conversation_history = history.recent_messages(db, session_id)
    history.save_chat_message(db, session_id, "user", message)

    context = extract_style_context(message, conversation_history)
    exclude_ids = _recent_pick_ids(db, session_id)
    buckets = retrieval.candidates_by_slot(db, context, exclude_garment_ids=exclude_ids)
    recommendation = compose_outfit(buckets, context)

    outfit_record = history.save_outfit(db, session_id, message, recommendation)
    history.save_chat_message(db, session_id, "assistant", recommendation.explanation)

    return StylistTurnResult(
        reply=recommendation.explanation,
        recommendation=recommendation,
        outfit_record=outfit_record,
    )
