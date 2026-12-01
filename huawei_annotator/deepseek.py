"""Compatibility wrapper; transport lives in api_client.py."""
from copy import deepcopy

from .api_client import APIClient, read_credential
from .config import load_control

BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"


def read_key():
    return read_credential(load_control("settings")["api"])


class DeepSeek(APIClient):
    def __init__(self, *, model, judge_model, max_tokens):
        settings = deepcopy(load_control("settings")["api"])
        settings.update(provider="openai_compatible", base_url=BASE_URL,
                        model=model, judge_model=judge_model, max_tokens=max_tokens,
                        response_format={"type": "json_object"},
                        extra_body={"thinking": {"type": "disabled"}})
        super().__init__(settings)
