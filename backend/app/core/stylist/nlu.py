"""
Natural-language understanding for the AI stylist: turns a free-text
request (+ recent conversation) into a structured `StyleContext` via the
configured LLM backend (local Gemma 4 E4B by default, Gemini fallback —
see app.core.llm).

This is the ONLY place the LLM is asked to produce structured data about
the user's *intent*. It never chooses actual garment IDs — that's
retrieval.py's job, grounded in the real catalog — and never invents items.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.core.llm.base import Message
from app.core.llm.registry import get_backend_with_fallback

_SYSTEM_PROMPT = """You are the natural-language-understanding component of a fashion stylist app.
Given a user's message (and recent conversation for context), extract their styling intent as a
JSON object with EXACTLY these fields:

{
  "occasion": string or null,            // e.g. "job interview", "casual outing", "wedding"
  "location_or_climate": string or null, // e.g. "Tokyo in winter", "hot and humid"
  "style_preferences": [string],         // e.g. ["monochrome", "minimalist"]
  "color_preferences": [string],         // e.g. ["black", "white"]
  "formality": string or null,           // one of: "very casual", "casual", "smart casual", "business", "formal"
  "notes": string or null                // anything else relevant that doesn't fit above
}

Only use information the user actually stated or clearly implied. Use null / empty lists for
anything not mentioned. Respond with ONLY the JSON object, no other text, no markdown fences."""


@dataclass
class StyleContext:
    occasion: Optional[str] = None
    location_or_climate: Optional[str] = None
    style_preferences: List[str] = field(default_factory=list)
    color_preferences: List[str] = field(default_factory=list)
    formality: Optional[str] = None
    notes: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_llm_json(cls, data: Dict[str, Any]) -> "StyleContext":
        return cls(
            occasion=data.get("occasion"),
            location_or_climate=data.get("location_or_climate"),
            style_preferences=list(data.get("style_preferences") or []),
            color_preferences=list(data.get("color_preferences") or []),
            formality=data.get("formality"),
            notes=data.get("notes"),
            raw=data,
        )

    def to_search_text(self) -> str:
        """Collapse the structured context into one string suitable as a
        semantic-search query against the garment catalog's embeddings."""
        parts = [
            self.occasion,
            self.formality,
            self.location_or_climate,
            " ".join(self.style_preferences),
            " ".join(self.color_preferences),
            self.notes,
        ]
        return " ".join(p for p in parts if p).strip()


def extract_style_context(message: str, conversation_history: List[Message]) -> StyleContext:
    """Run NLU over the latest user message, using recent turns for context
    (e.g. 'the interview' referring back to something mentioned earlier)."""
    backend = get_backend_with_fallback()

    messages: List[Message] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    messages.extend(conversation_history[-6:])  # a few recent turns, not the whole history
    messages.append({"role": "user", "content": message})

    response = backend.run(messages, expect_json=True, temperature=0.2, max_tokens=400)
    return StyleContext.from_llm_json(response.parsed_json)
