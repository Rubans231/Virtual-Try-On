"""
AI Stylist chat endpoint. Usable before any try-on generation happens — it
only ever selects existing garments from the catalog via
app.core.stylist.retrieval and never generates an image itself. See
docs/ai_stylist_architecture.md.
"""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.stylist import history
from app.core.stylist.engine import handle_message
from app.db.session import SessionLocal
from app.models.garment import Garment

router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


def _garment_out(garment: Optional[Garment]) -> Optional[dict]:
    if garment is None:
        return None
    return {
        "id": str(garment.id),
        "image": (garment.processed_image_path or "").replace("\\", "/"),
        "metadata": garment.metadata_json,
    }


@router.post("/chat")
def stylist_chat(payload: ChatRequest, db: Session = Depends(get_db)):
    if not payload.message or not payload.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    session_id = payload.session_id or str(uuid.uuid4())
    result = handle_message(db, session_id, payload.message)
    rec = result.recommendation

    return {
        "session_id": session_id,
        "reply": result.reply,
        "outfit": {
            "top": _garment_out(rec.top),
            "bottom": _garment_out(rec.bottom),
            "shoes": _garment_out(rec.shoes),
            "accessories": [_garment_out(g) for g in rec.accessories],
            "confidence": rec.confidence,
        },
        "outfit_id": str(result.outfit_record.id),
    }


@router.get("/history/{session_id}")
def stylist_history(session_id: str, db: Session = Depends(get_db)):
    outfits = history.recent_outfits(db, session_id, limit=20)
    return {
        "session_id": session_id,
        "outfits": [
            {
                "id": str(o.id),
                "request_text": o.request_text,
                "confidence": o.confidence,
                "explanation": o.explanation,
                "created_at": o.created_at.isoformat() if o.created_at else None,
                "top_garment_id": str(o.top_garment_id) if o.top_garment_id else None,
                "bottom_garment_id": str(o.bottom_garment_id) if o.bottom_garment_id else None,
                "shoes_garment_id": str(o.shoes_garment_id) if o.shoes_garment_id else None,
                "accessory_garment_ids": o.accessory_garment_ids,
            }
            for o in outfits
        ],
    }
