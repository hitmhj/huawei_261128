"""Huawei hm_aigc model client used by every annotation stage."""
from .config import canonical_json
from .model import Fatal, JUDGE_STAGES, Rejected, VISION_STAGES, encode_image
from .schema import Invalid, parse_json


class APIClient:
    def __init__(self, settings):
        self.settings = settings
        self._aigc = None
        if not settings.get("sub_account_name", "").strip():
            raise Fatal("api.sub_account_name must be configured")

    def close(self):
        pass

    def complete(self, stage, system, payload, image):
        content = [{"type": "text", "text": system + "\n\n" + canonical_json(payload)}]
        if stage in VISION_STAGES:
            media, data = encode_image(image, self.settings["max_image_bytes"])
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{media};base64,{data}"},
            })
        model = self.settings["judge_model"] if stage in JUDGE_STAGES else self.settings["model"]
        body = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
        }
        response = self._request(body)
        return parse_json(self._response_text(response))

    def _request(self, body):
        if self._aigc is None:
            try:
                import hmwrangler_init  # noqa: F401
                from hmwrangler import hm_aigc
            except ImportError:
                raise Fatal("hmwrangler is not available in the active Python environment") from None
            self._aigc = hm_aigc
        try:
            response = self._aigc.aigc_managed(
                model_agent=self.settings["model_agent"],
                req_data=body,
                sub_account_name=self.settings["sub_account_name"],
                model=body["model"],
                timeout=self.settings["timeout_seconds"],
            )
        except Exception as exc:
            if "timeout" in type(exc).__name__.lower():
                raise Invalid("connection", "hm_aigc request timed out") from None
            raise Fatal(f"hm_aigc request failed: {type(exc).__name__}") from None
        if isinstance(response, str):
            response = parse_json(response)
        if not isinstance(response, dict):
            raise Invalid("response", "hm_aigc response must be a JSON object")
        return response

    @staticmethod
    def _response_text(response):
        if response.get("error"):
            raise Invalid("response", "hm_aigc returned an error object")
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise Invalid("response", "hm_aigc returned no completion choices")
        choice = choices[0]
        reason = choice.get("finish_reason")
        message = choice.get("message")
        message = message if isinstance(message, dict) else {}
        if reason == "content_filter" or message.get("refusal"):
            raise Rejected("refusal", "model declined the request")
        if reason == "length":
            raise Invalid("truncated", "response exceeded the model output limit")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise Invalid("json", "hm_aigc returned no JSON content")
        return text
