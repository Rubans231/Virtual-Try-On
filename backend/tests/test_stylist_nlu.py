"""
Tests for app.core.stylist.nlu — StyleContext's parsing/serialization, and
extract_style_context's prompt assembly. The LLM call itself is mocked
(get_backend_with_fallback) since NLU quality is a model-eval concern, not
a unit-test concern — see the "Testing like an AI engineer" note in
docs/ai_stylist_architecture.md for why that split matters.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.llm.base import LLMResponse
from app.core.stylist.nlu import StyleContext, extract_style_context


def test_style_context_from_llm_json_fills_all_fields():
    data = {
        "occasion": "job interview",
        "location_or_climate": "Tokyo in winter",
        "style_preferences": ["monochrome", "minimalist"],
        "color_preferences": ["black"],
        "formality": "business",
        "notes": "prefers layers",
    }
    context = StyleContext.from_llm_json(data)

    assert context.occasion == "job interview"
    assert context.location_or_climate == "Tokyo in winter"
    assert context.style_preferences == ["monochrome", "minimalist"]
    assert context.formality == "business"
    assert context.raw == data


def test_style_context_from_llm_json_tolerates_missing_fields():
    # A local small model might omit keys even when told not to.
    context = StyleContext.from_llm_json({"occasion": "wedding"})

    assert context.occasion == "wedding"
    assert context.style_preferences == []
    assert context.color_preferences == []
    assert context.formality is None


def test_to_search_text_joins_only_present_fields():
    context = StyleContext(occasion="job interview", formality="business", style_preferences=["monochrome"])

    text = context.to_search_text()

    assert "job interview" in text
    assert "business" in text
    assert "monochrome" in text


def test_to_search_text_empty_when_nothing_extracted():
    assert StyleContext().to_search_text() == ""


def test_extract_style_context_sends_system_prompt_and_recent_history():
    fake_backend = MagicMock()
    fake_backend.run.return_value = LLMResponse(
        text='{"occasion": "casual outing"}',
        backend="fake",
        duration_seconds=0.1,
        parsed_json={"occasion": "casual outing"},
    )

    history = [{"role": "user", "content": "earlier message"}, {"role": "assistant", "content": "earlier reply"}]

    with patch("app.core.stylist.nlu.get_backend_with_fallback", return_value=fake_backend):
        context = extract_style_context("something casual", history)

    assert context.occasion == "casual outing"

    call_kwargs = fake_backend.run.call_args
    sent_messages = call_kwargs.args[0] if call_kwargs.args else call_kwargs.kwargs["messages"]
    assert sent_messages[0]["role"] == "system"
    assert sent_messages[-1] == {"role": "user", "content": "something casual"}
    assert call_kwargs.kwargs["expect_json"] is True
