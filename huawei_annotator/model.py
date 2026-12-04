"""Provider-independent model interface, request budget and image handling."""
import base64
from pathlib import Path
from threading import Lock
from typing import Protocol

from .schema import Invalid, MEDIA

JUDGE_STAGES = {"summary_review", "macro_review", "transcription_review", "coverage"}
VISION_STAGES = {"metadata", "macro_blocks", "macro_repair", "propositions"} | JUDGE_STAGES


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
        self._used = 0
        self.lock = Lock()

    @property
    def used(self):
        with self.lock:
            return self._used

    @property
    def exhausted(self):
        with self.lock:
            return self.remaining == 0

    def complete(self, stage, system, payload, image):
        with self.lock:
            if self.remaining == 0:
                raise Rejected("budget", "model request budget exhausted")
            if self.remaining is not None:
                self.remaining -= 1
            self._used += 1
        return self.backend.complete(stage, system, payload, image)


def encode_image(image, max_bytes=5_000_000):
    if image is None:
        raise RuntimeError("vision stage requires an image")
    if image.is_symlink():
        raise Rejected("image", "symlinked images are not accepted")
    try:
        with image.open("rb") as stream:
            data = stream.read(max_bytes + 1)
    except OSError as exc:
        raise Rejected("image", "cannot read image") from exc
    if not data or len(data) > max_bytes:
        raise Rejected("image", f"image is empty or exceeds the {max_bytes} byte input cap")
    return MEDIA[image.suffix.lower()], base64.b64encode(data).decode("ascii")
