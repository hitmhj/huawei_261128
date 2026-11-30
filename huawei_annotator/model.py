"""Official SDK adapter; the rest of the project can run without the SDK."""
import base64
import json
from pathlib import Path
from threading import Lock
from typing import Protocol

from .schema import Invalid, MEDIA, parse_json

DEFAULT_MODEL = "claude-opus-5-5"
MAX_IMAGE_BYTES = 5_000_000
JUDGE_STAGES = {"macro_review", "transcription_review", "coverage"}
VISION_STAGES = {"metadata", "macro_blocks", "macro_repair", "propositions"} | JUDGE_STAGES
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                   "claude-fable-5-1", "claude-fable-5-2"}


class Rejected(Invalid):
    """Terminal for this sample, e.g. final refusal or unreadable image."""


class Fatal(RuntimeError):
    """Misconfigured or unavailable service; do not retry it across the dataset."""


class Model(Protocol):
    def complete(self, stage: str, system: str, payload: dict, image: Path | None) -> object: ...


class RequestBudget:
    """Thread-safe client-call cap. Rejected/retried calls consume a slot."""

    def __init__(self, backend, limit):
        self.backend = backend
        self.limit = limit
        self.remaining = limit
        self.lock = Lock()

    @property
    def used(self):
        with self.lock:
            return self.limit - self.remaining

    def complete(self, stage, system, payload, image):
        with self.lock:
            if self.remaining == 0:
                raise Rejected("budget", "model request budget exhausted")
            self.remaining -= 1
        return self.backend.complete(stage, system, payload, image)


def encode_image(image):
    if image is None:
        raise RuntimeError("vision stage requires an image")
    if image.is_symlink():
        raise Rejected("image", "symlinked images are not accepted")
    try:
        with image.open("rb") as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
    except OSError as exc:
        raise Rejected("image", "cannot read image") from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise Rejected("image", "image is empty or exceeds the 5 MB input cap")
    return MEDIA[image.suffix.lower()], base64.b64encode(data).decode("ascii")


class Claude:
    def __init__(self, *, model, judge_model, max_tokens, effort, fallback):
        import anthropic

        self.sdk = anthropic
        self.client = anthropic.Anthropic(max_retries=0, timeout=180.0)
        self.model = model
        self.judge_model = judge_model
        self.max_tokens = max_tokens
        self.effort = effort
        self.fallback = fallback

    def close(self):
        self.client.close()

    def complete(self, stage, system, payload, image):
        content = []
        if stage in VISION_STAGES:
            media, data = encode_image(image)
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": media, "data": data,
            }})
        content.append({"type": "text", "text": json.dumps(payload, ensure_ascii=False)})
        model = self.judge_model if stage in JUDGE_STAGES else self.model
        fallback = ({"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
                    if self.fallback and model in FALLBACK_MODELS else {})
        try:
            with self.client.beta.messages.stream(
                model=model, max_tokens=self.max_tokens, system=system,
                thinking={"type": "adaptive"}, output_config={"effort": self.effort},
                messages=[{"role": "user", "content": content}], **fallback,
            ) as stream:
                response = stream.get_final_message()
        except self.sdk.APIConnectionError as exc:
            raise Invalid("connection", "API connection failed or timed out") from exc
        except self.sdk.APIStatusError as exc:
            status = exc.status_code
            if status == 429 and isinstance(exc.body, dict):
                body = exc.body.get("error", exc.body)
                details = body.get("details") if isinstance(body, dict) else None
                if isinstance(details, dict) and details.get("error_code") == "enforced_spend_limit_reached":
                    raise Fatal("API spend limit reached") from None
            if (status in {408, 409, 429} or status >= 500) and exc.response.headers.get("x-should-retry") != "false":
                raise Invalid("transient_api", f"retryable API status {status}") from exc
            if status in {413, 422}:
                raise Rejected("request", f"sample request rejected (HTTP {status})") from exc
            raise Fatal(f"non-retryable API status {status}; check provider configuration") from None
        if response.stop_reason == "refusal":
            raise Rejected("refusal", "model declined the request")
        if response.stop_reason == "max_tokens":
            raise Invalid("truncated", "response exceeded max_tokens")
        if response.stop_reason != "end_turn":
            raise Invalid("response", "unexpected model stop reason")
        text = []
        for block in response.content:
            if block.type == "fallback":
                text.clear()  # Do not concatenate partial JSON from the declined model.
            elif block.type == "text":
                text.append(block.text)
        return parse_json("".join(text))
