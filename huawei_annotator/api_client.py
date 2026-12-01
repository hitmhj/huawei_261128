"""The only provider-specific API transport used by the annotation pipeline.

The pipeline depends on APIClient.complete(). To support another provider, keep
that interface and adapt _request() plus _response_text() to its API contract.
"""
import json
import os
from pathlib import Path
import stat
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import PROJECT, canonical_json
from .model import Fatal, JUDGE_STAGES, Rejected, VISION_STAGES, encode_image
from .schema import Invalid, parse_json


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_credential(settings, project=PROJECT):
    key = os.environ.get(settings["api_key_env"], "").strip()
    if not key:
        path = project / settings["api_key_file"]
        try:
            directory = path.parent.lstat()
            if not stat.S_ISDIR(directory.st_mode) or directory.st_mode & 0o077 or directory.st_uid != os.getuid():
                raise Fatal("credential directory must be private and owned by the job user")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                meta = os.fstat(stream.fileno())
                if not stat.S_ISREG(meta.st_mode) or meta.st_mode & 0o077 or meta.st_uid != os.getuid():
                    raise Fatal("credential file must be private and owned by the job user")
                if meta.st_size > 512:
                    raise Fatal("credential file is too large")
                key = stream.read(513).decode("ascii").strip()
        except FileNotFoundError:
            raise Fatal("API credential is not configured for this job") from None
        except (OSError, UnicodeError):
            raise Fatal("cannot read the private API credential") from None
    if not key or len(key) > 512 or any(not 33 <= ord(char) <= 126 for char in key):
        raise Fatal("API credential must be a single token")
    return key


class APIClient:
    def __init__(self, settings, *, project=PROJECT):
        if settings.get("provider") != "openai_compatible":
            raise Fatal("unsupported API provider; adapt APIClient._request() for this service")
        self.settings = settings
        self.key = read_credential(settings, project)
        self.url = settings["base_url"].rstrip("/") + settings["endpoint"]
        self.opener = build_opener(_NoRedirect())

    def close(self):
        self.opener.close()

    def complete(self, stage, system, payload, image):
        content = canonical_json(payload)
        if stage in VISION_STAGES:
            media, data = encode_image(image, self.settings["max_image_bytes"])
            content = [
                {"type": "image_url", "image_url": {
                    "url": f"data:{media};base64,{data}", "detail": self.settings["image_detail"]}},
                {"type": "text", "text": content},
            ]
        model = self.settings["judge_model"] if stage in JUDGE_STAGES else self.settings["model"]
        request = {
            "model": model,
            "max_tokens": self.settings["max_tokens"],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content}],
            **self.settings.get("extra_body", {}),
        }
        if self.settings.get("response_format") is not None:
            request["response_format"] = self.settings["response_format"]
        try:
            response = self._request(request)
            return parse_json(self._response_text(response))
        except HTTPError as exc:
            status = exc.code
            if status in {408, 409, 429} or status >= 500:
                raise Invalid("transient_api", f"retryable API status {status}") from None
            if status in {413, 422}:
                raise Rejected("request", f"sample request rejected (HTTP {status})") from None
            raise Fatal(f"non-retryable API status {status}; check provider configuration") from None
        except (URLError, TimeoutError):
            raise Invalid("connection", "API connection failed or timed out") from None

    def _request(self, body):
        """Send one request. This is the only provider transport to customize."""
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   **self.settings.get("headers", {})}
        request = Request(self.url, data=canonical_json(body).encode("utf-8"), headers=headers, method="POST")
        with self.opener.open(request, timeout=self.settings["timeout_seconds"]) as stream:
            raw = stream.read()
        value = parse_json(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise Invalid("response", "API response must be a JSON object")
        return value

    @staticmethod
    def _response_text(response):
        """Extract text and map terminal provider states without exposing secrets."""
        if response.get("error"):
            raise Invalid("response", "API returned an error object")
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise Invalid("response", "API returned no completion choices")
        choice = choices[0]
        reason = choice.get("finish_reason")
        message = choice.get("message")
        message = message if isinstance(message, dict) else {}
        if reason == "content_filter" or message.get("refusal"):
            raise Rejected("refusal", "model declined the request")
        if reason == "length":
            raise Invalid("truncated", "response exceeded max_tokens")
        if reason == "insufficient_system_resource":
            raise Invalid("transient_api", "provider reported insufficient system resources")
        if reason not in (None, "stop"):
            raise Invalid("response", "unexpected model finish reason")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise Invalid("json", "API JSON mode returned no content")
        return text
