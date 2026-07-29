# AI Stylist Architecture

Turns a free-text styling request into a complete outfit recommendation
drawn entirely from the existing garment catalog. It never generates an
image and never invents a garment — every recommendation is a real
`garments` row, and it's meant to run *before* try-on generation, not
after: try on the thing the stylist actually suggested.

## Data flow

```
POST /api/v1/stylist/chat  {message, session_id?}
        |
        v
1. history.recent_messages(session_id)     <- last few chat turns, for conversational context
        |
        v
2. nlu.extract_style_context(message, history)
        |  LLM call (Gemma 4 E4B local, or Gemini fallback)
        |  -> structured JSON: occasion, location/climate, style/color
        |     preferences, formality, notes
        v
3. history.recent_outfits(session_id)  -> exclude_garment_ids
        |  (steers away from repeating the immediately preceding outfit)
        v
4. retrieval.candidates_by_slot(context, exclude_garment_ids)
        |  pgvector semantic search over `garments`, bucketed into
        |  top / bottom / shoes / accessory by category keyword match
        v
5. composer.compose_outfit(buckets, context)
        |  picks best-ranked item per slot, computes confidence,
        |  asks the LLM to explain the picks (grounded in their real metadata)
        v
6. history.save_outfit(...) + history.save_chat_message(..., "assistant", explanation)
        |
        v
Response: {reply, outfit: {top, bottom, shoes, accessories, confidence}, outfit_id}
```

Every step past NLU is deterministic, ordinary retrieval/scoring code —
the LLM is used for exactly two things: turning free text into structured
constraints (step 2), and turning a chosen set of items into a natural-
language explanation (step 5). It never picks the items themselves.

## Why "recommend, don't generate"

The spec is explicit that the stylist shouldn't generate images — this
matters beyond just following instructions: an LLM asked to *describe* an
ideal outfit will happily invent a "charcoal wool blazer" that doesn't
exist in your catalog. Grounding every recommendation in a real
`Garment.id`, selected by retrieval rather than free generation, is what
makes "usable before generating a try-on image" actually true — the user
can immediately hand the recommended `garment.id` to the existing
`POST /tryon` endpoint.

## Data model

Two new tables (`backend/app/models/outfit.py`), neither touching
`garments`:

- **`stylist_chat_messages`** — one row per turn (`session_id`, `role`,
  `content`). Feeds `recent_messages()` back into NLU as conversational
  context.
- **`stylist_outfits`** — one row per recommendation: the request text, the
  LLM's structured `context_json`, the four slots as `Garment` foreign
  keys (`accessory_garment_ids` is a JSONB list, since an outfit can have
  more than one accessory), `confidence`, and `explanation`.

### Why session-scoped, not user-scoped

There's no `User`/auth model anywhere in this codebase — `garments` is a
single flat catalog with no ownership concept. Rather than bolt on a full
account system for this one feature, "the user's wardrobe" = the whole
catalog, and "the user's outfit history" = this `session_id`'s history — a
UUID the frontend generates and persists (e.g. `localStorage`), not a
login. If accounts get added later, migrating is additive: add a
`user_id` column, keep `session_id` as an anonymous fallback.

## Confidence scoring

```
slots_filled_ratio = (top? + bottom? + shoes?) / 3       # coverage
avg_similarity      = mean cosine similarity of chosen items to the query
confidence          = 0.5 * slots_filled_ratio + 0.5 * avg_similarity
```

Half the score rewards actually finding something for every core slot;
half rewards how well what it found matches the request. Two edge cases
worth knowing about, both covered by `tests/test_stylist_composer.py`:

- **No query text at all** (e.g. a message with no extractable style
  signal) — similarity defaults to a neutral 0.5 rather than 0, since
  "we found items but had nothing to rank them against" isn't the same as
  "these items are a bad match."
- **Nothing matched at all** — confidence is forced to exactly 0.0. An
  earlier version of this formula let the neutral-0.5 fallback apply here
  too, which meant an empty outfit (no top, no bottom, no shoes) still
  scored 0.25 — caught by the test suite, not manually.

Cosine similarity itself comes from pgvector's L2 distance on normalized
embeddings: `cos_sim = 1 - (L2_distance^2)/2` (see
`retrieval._l2_distance_to_similarity` for the derivation).

## Category → slot mapping

`retrieval.SLOT_CATEGORY_KEYWORDS` is a keyword substring match against the
`category` field `extract_metadata_task`'s Gemini captioning already
populates in `garments.metadata_json` — not a rigid enum, since captioned
category phrasing varies ("blue denim jacket" vs. "jacket"). Extend the
keyword lists as your catalog's vocabulary grows; this is the one place
worth a manual sanity check after ingesting a new batch of garments with
unusual category phrasing.

## API

```
POST /api/v1/stylist/chat
  { "message": "I have a job interview tomorrow", "session_id": "..." }
  -> { session_id, reply, outfit: {top, bottom, shoes, accessories, confidence}, outfit_id }

GET /api/v1/stylist/history/{session_id}
  -> { session_id, outfits: [...] }
```

`session_id` is optional on the first call — the server generates one and
returns it; the frontend should persist it (e.g. `localStorage`) and send
it on every subsequent call in that browser session.

## Testing approach

Split the same way `docs/generation_backends.md`'s testing guidance
recommends: `nlu.py` and `composer.py`'s LLM calls are mocked in tests
(`tests/test_stylist_nlu.py`, `tests/test_stylist_composer.py`) — testing
whether the LLM's *output quality* is good is a model-eval concern, not a
unit test's job. What the tests actually check is control flow and math
that has no business being wrong regardless of which LLM backend is
active: does the system prompt get sent, does `expect_json` get set, does
the confidence formula produce sane numbers at the edges.
`retrieval.py`'s category/similarity math is tested directly
(`tests/test_stylist_retrieval.py`); the actual pgvector query needs a
live Postgres and isn't covered by these unit tests.

## Known limitations

- **Small-model NLU is the weak point.** A 4B-class local model doing
  slot-extraction on casual, ambiguous text will sometimes miss or
  misread intent — that's inherent to the model size, not something the
  prompt engineering here fully solves. The Gemini fallback is meaningfully
  more reliable at this if quality matters more than running fully local.
- **No cross-session personalization.** "I like monochrome outfits,"
  mentioned in one session, doesn't carry over to a new `session_id` (new
  browser, cleared storage, etc.) — there's nowhere to persist it without
  a user model.
- **Category taxonomy is only as good as captioning.** If
  `extract_metadata_task` mis-tags or skips a garment (e.g.
  `GEMINI_API_KEY` unset), that item won't surface in any slot bucket,
  silently — it just won't appear as a candidate.

## Frontend integration

See `frontend/src/components/StylistChat.tsx` — a chat panel on the main
page, above the garment grid, so styling advice happens before (and can
drive) garment selection rather than being a separate disconnected
feature. Selecting a recommended item from the stylist's response sets it
as the active garment for try-on, same as clicking a thumbnail in
`GarmentSelector`.
