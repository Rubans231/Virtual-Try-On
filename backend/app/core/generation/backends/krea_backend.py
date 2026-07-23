"""
TEMPLATE — not a working integration.

This is a starting point for wiring up a hosted image-generation API (Krea,
or any other "Future API" backend) behind the `ImageGenerationBackend`
interface. It is intentionally left unimplemented: I don't have a verified,
current Krea API contract (auth scheme, endpoint, request/response shape) to
build against, and shipping a guessed implementation would silently fail (or
worse, silently do the wrong thing) instead of failing loudly.

To finish this backend:
    1. Check Krea's current API docs for the image-generation / edit endpoint,
       auth header format, and response shape.
    2. Fill in `_call_api()` below.
    3. Add `KREA_API_KEY` (and any other needed settings) to `config.py`.
    4. Add "krea" to GENERATION_BACKENDS_ENABLED once it's tested.
    5. Remove this docstring's warning and the NotImplementedError.

Everything else — the interface, timing, structured logging, error
normalization — is already handled by `ImageGenerationBackend.run()`; this
class only needs `_generate()` to actually call the API and return a path
to the saved result image.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import InferenceError, ModelLoadError


class KreaBackend(ImageGenerationBackend):
    name = "krea"

    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> Tuple[str, Dict[str, Any]]:
        raise ModelLoadError(
            "KreaBackend is a template and has not been implemented — "
            "see the module docstring in krea_backend.py.",
            backend=self.name,
        )

        # --- sketch of what a finished implementation looks like ---
        # try:
        #     result_bytes = self._call_api(person_image_path, garment_image_path)
        # except Exception as exc:
        #     raise InferenceError(f"Krea API call failed: {exc}", backend=self.name, cause=exc) from exc
        #
        # output_path = person_image_path.rsplit(".", 1)[0] + "_krea_tryon.png"
        # with open(output_path, "wb") as f:
        #     f.write(result_bytes)
        # return output_path, {"engine": "krea-api"}

    def _call_api(self, person_image_path: str, garment_image_path: str) -> bytes:
        """TODO: implement against Krea's actual API contract."""
        raise NotImplementedError
