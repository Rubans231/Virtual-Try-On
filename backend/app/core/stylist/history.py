"""
Persistence for stylist conversations and recommended outfits, scoped by a
frontend-generated `session_id` — there's no user auth/User model anywhere
in this codebase, so "the user's outfit history" means "this browser
session's outfit history" for now. See docs/ai_stylist_architecture.md.
"""
from __future__ import annotations

from typing import List

from sqlalchemy.orm import Session

from app.core.llm.base import Message
from app.core.stylist.composer import OutfitRecommendation
from app.models.outfit import ChatMessage, Outfit


def save_chat_message(db: Session, session_id: str, role: str, content: str) -> ChatMessage:
    message = ChatMessage(session_id=session_id, role=role, content=content)
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def recent_messages(db: Session, session_id: str, *, limit: int = 6) -> List[Message]:
    """Most recent turns first is easier to query; the LLM wants them
    chronological, hence the `reversed()`."""
    rows = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
        .all()
    )
    return [{"role": row.role, "content": row.content} for row in reversed(rows)]


def save_outfit(
    db: Session, session_id: str, request_text: str, recommendation: OutfitRecommendation
) -> Outfit:
    outfit = Outfit(
        session_id=session_id,
        request_text=request_text,
        context_json=recommendation.context.raw if recommendation.context else None,
        top_garment_id=recommendation.top.id if recommendation.top else None,
        bottom_garment_id=recommendation.bottom.id if recommendation.bottom else None,
        shoes_garment_id=recommendation.shoes.id if recommendation.shoes else None,
        accessory_garment_ids=[str(g.id) for g in recommendation.accessories] or None,
        confidence=recommendation.confidence,
        explanation=recommendation.explanation,
    )
    db.add(outfit)
    db.commit()
    db.refresh(outfit)
    return outfit


def recent_outfits(db: Session, session_id: str, *, limit: int = 5) -> List[Outfit]:
    return (
        db.query(Outfit)
        .filter(Outfit.session_id == session_id)
        .order_by(Outfit.created_at.desc())
        .limit(limit)
        .all()
    )
