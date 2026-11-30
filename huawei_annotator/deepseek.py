"""DeepSeek's official OpenAI-compatible vision endpoint."""
import json
import logging
import os
from pathlib import Path
import stat

from .model import Fatal, JUDGE_STAGES, Rejected, VISION_STAGES, encode_image
from .schema import Invalid, parse_json

DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"

KEY_FILE = Path(__file__).resolve().parents[1] / ".secrets" / "deepseek_api_key"


def read_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        try:
            directory = KEY_FILE.parent.lstat()
            if not stat.S_ISDIR(directory.st_mode) or directory.st_mode & 0o077 or directory.st_uid != os.getuid():
                raise Fatal("DeepSeek credential directory must be private and owned by the job user")
            fd = os.open(KEY_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                meta = os.fstat(stream.fileno())
                if not stat.S_ISREG(meta.st_mode) or meta.st_mode & 0o077 or meta.st_uid != os.getuid():
                    raise Fatal("DeepSeek credential file must be private and owned by the job user")
                if meta.st_size > 512:
                    raise Fatal("DeepSeek credential file is too large")
                key = stream.read(513).decode("ascii").strip()
        except FileNotFoundError:
            raise Fatal("DeepSeek credential is not configured for this job") from None
        except (OSError, UnicodeError):
            raise Fatal("cannot read the private DeepSeek credential") from None
    if not key or len(key) > 512 or any(not 33 <= ord(char) <= 126 for char in key):
        raise Fatal("DeepSeek credential must be a single token")
    return key


class DeepSeek:
    def __init__(self, *, model, judge_model, max_tokens):
        key = read_key()

        import openai

        # Suppress request bodies and trace dumps even if SDK debug was enabled elsewhere.
        for logger in ("openai", "openai._base_client", "httpx", "httpx2", "httpcore", "httpcore2"):
            logging.getLogger(logger).setLevel(logging.WARNING)
        self.sdk = openai
        self.client = openai.OpenAI(
            api_key=key, base_url=BASE_URL, max_retries=0, timeout=120.0,
            default_headers={"OpenAI-Organization": openai.Omit(), "OpenAI-Project": openai.Omit()},
            http_client=openai.DefaultHttpxClient(follow_redirects=False),
        )
        self.model = model
        self.judge_model = judge_model
        self.max_tokens = max_tokens

    def close(self):
        self.client.close()

    def complete(self, stage, system, payload, image):
        content = json.dumps(payload, ensure_ascii=False)
        if stage in VISION_STAGES:
            media, data = encode_image(image)
            content = [
                {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}", "detail": "high"}},
                {"type": "text", "text": content},
            ]
        try:
            response = self.client.chat.completions.create(
                model=self.judge_model if stage in JUDGE_STAGES else self.model,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
                messages=[{"role": "system", "content": system + "\nReturn a single JSON object."},
                          {"role": "user", "content": content}],
            )
        except self.sdk.APIConnectionError:
            raise Invalid("connection", "DeepSeek connection failed or timed out") from None
        except self.sdk.APIStatusError as exc:
            status = exc.status_code
            if status in {408, 409, 429} or status >= 500:
                raise Invalid("transient_api", f"retryable DeepSeek API status {status}") from None
            if status in {413, 422}:
                raise Rejected("request", f"DeepSeek rejected the sample (HTTP {status})") from None
            raise Fatal(f"non-retryable DeepSeek API status {status}; check provider configuration") from None
        except self.sdk.APIError:
            raise Invalid("response", "DeepSeek returned an invalid API response") from None

        if not response.choices:
            raise Invalid("response", "DeepSeek returned no completion choices")
        choice = response.choices[0]
        if choice.finish_reason == "content_filter" or getattr(choice.message, "refusal", None):
            raise Rejected("refusal", "DeepSeek declined the request")
        if choice.finish_reason == "length":
            raise Invalid("truncated", "response exceeded max_tokens")
        if choice.finish_reason == "insufficient_system_resource":
            raise Invalid("transient_api", "DeepSeek reported insufficient system resources")
        if choice.finish_reason != "stop":
            raise Invalid("response", "unexpected DeepSeek finish reason")
        text = choice.message.content
        if not isinstance(text, str) or not text.strip():
            raise Invalid("json", "DeepSeek JSON mode returned no content")
        return parse_json(text)
