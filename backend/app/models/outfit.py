"""
New tables for the AI stylist. Doesn't touch `garments.py` — outfits
reference garments by foreign key, they don't duplicate garment data.

Scoped by `session_id` (a frontend-generated UUID, not a login) rather than
a `user_id`, because there's no auth/User model anywhere in this codebase
yet. See docs/ai_stylist_architecture.md for the reasoning — adding full
accounts was out of scope for this feature.
"""
import uuid

from sqlalchemy import Column, DateTime, Float, ForeignKey, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID

from app.db.base_class import Base


class ChatMessage(Base):
    """One turn of the stylist conversation. Persisted so a session survives
    a page reload and so recent turns can be fed back to the LLM as
    context (see app.core.stylist.history.recent_messages)."""

    __tablename__ = "stylist_chat_messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String, nullable=False, index=True)
    role = Column(String, nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Outfit(Base):
    """A single recommended outfit. This is the 'outfit history' the spec
    asks the stylist to use — later turns can look at what was already
    suggested in this session (see app.core.stylist.history.recent_outfits)."""

    __tablename__ = "stylist_outfits"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(String, nullable=False, index=True)

    request_text = Column(Text, nullable=False)
    # Structured slots extracted by the LLM's NLU step (occasion, weather,
    # style/color preferences, formality) — see app.core.stylist.nlu.
    context_json = Column(JSONB, nullable=True)

    top_garment_id = Column(UUID(as_uuid=True), ForeignKey("garments.id"), nullable=True)
    bottom_garment_id = Column(UUID(as_uuid=True), ForeignKey("garments.id"), nullable=True)
    shoes_garment_id = Column(UUID(as_uuid=True), ForeignKey("garments.id"), nullable=True)
    # List of garment id strings — an outfit can have more than one accessory.
    accessory_garment_ids = Column(JSONB, nullable=True)

    confidence = Column(Float, nullable=False, default=0.0)
    explanation = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
