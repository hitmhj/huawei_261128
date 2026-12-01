"""Unified model transport for hm_aigc and OpenAI-compatible services.

The pipeline only depends on APIClient.complete(). Provider-specific request
shape and transport stay in this module.
"""
import os
from pathlib import Path
import stat
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import PROJECT, canonical_json
from .model import Fatal, JUDGE_STAGES, Rejected, VISION_STAGES, encode_image
from .schema import Invalid, parse_json

PROVIDERS = {"openai_compatible", "hm_aigc"}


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
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            fd = os.open(path, flags)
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
        self.provider = settings.get("provider")
        if self.provider not in PROVIDERS:
            raise Fatal(f"unsupported API provider: {self.provider}")
        self.settings = settings
        self.key = None
        self.opener = None
        self.url = None
        self._aigc = None
        if self.provider == "openai_compatible":
            self.key = read_credential(settings, project)
            self.url = settings["base_url"].rstrip("/") + settings["endpoint"]
            self.opener = build_opener(_NoRedirect())

    def close(self):
        if self.opener is not None:
            self.opener.close()

    def complete(self, stage, system, payload, image):
        text = canonical_json(payload)
        image_item = None
        if stage in VISION_STAGES:
            media, data = encode_image(image, self.settings["max_image_bytes"])
            image_item = {"type": "image_url", "image_url": {
                "url": f"data:{media};base64,{data}", "detail": self.settings["image_detail"]}}
        model = self.settings["judge_model"] if stage in JUDGE_STAGES else self.settings["model"]
        if self.provider == "hm_aigc":
            content = [{"type": "text", "text": system + "\n\n" + text}]
            if image_item is not None:
                content.append(image_item)
            messages = [{"role": "user", "content": content}]
        else:
            content = text
            if image_item is not None:
                content = [image_item, {"type": "text", "text": text}]
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": content}]
        request = {"model": model, "messages": messages,
                   **self.settings.get("extra_body", {})}
        if self.settings.get("max_tokens") is not None:
            request["max_tokens"] = self.settings["max_tokens"]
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
        if self.provider == "hm_aigc":
            return self._request_hm_aigc(body)
        return self._request_openai(body)

    def _request_openai(self, body):
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   **self.settings.get("headers", {})}
        request = Request(self.url, data=canonical_json(body).encode("utf-8"), headers=headers, method="POST")
        with self.opener.open(request, timeout=self.settings["timeout_seconds"]) as stream:
            raw = stream.read()
        value = parse_json(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise Invalid("response", "API response must be a JSON object")
        return value

    def _request_hm_aigc(self, body):
        account = self.settings.get("sub_account_name", "").strip()
        if not account:
            raise Fatal("api.sub_account_name must be configured for hm_aigc")
        if self._aigc is None:
            try:
                import hmwrangler_init  # noqa: F401
                from hmwrangler import hm_aigc
            except ImportError:
                raise Fatal("hmwrangler is not installed in the active Python environment") from None
            self._aigc = hm_aigc
        try:
            response = self._aigc.aigc_managed(
                model_agent=self.settings["model_agent"],
                req_data=body,
                sub_account_name=account,
                model=body["model"],
                timeout=self.settings["timeout_seconds"],
            )
        except Exception as exc:
            name = type(exc).__name__.lower()
            if "timeout" in name or "connection" in name or "rate" in name:
                raise Invalid("transient_api", f"hm_aigc request failed: {type(exc).__name__}") from None
            raise Fatal(f"hm_aigc request failed: {type(exc).__name__}") from None
        if isinstance(response, str):
            response = parse_json(response)
        if not isinstance(response, dict):
            raise Invalid("response", "hm_aigc response must be a JSON object")
        return response

    @staticmethod
    def _response_text(response):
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
