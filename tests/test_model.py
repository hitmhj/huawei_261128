from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, mock_open, patch

from huawei_annotator.model import Claude, DEFAULT_MODEL, Rejected
from huawei_annotator.schema import Invalid


class ModelAdapterTests(unittest.TestCase):
    def setUp(self):
        constructor = self.enter_patch()
        self.client = constructor.return_value
        self.stream = self.client.beta.messages.stream.return_value.__enter__.return_value
        self.model = Claude(model=DEFAULT_MODEL, judge_model=DEFAULT_MODEL, max_tokens=8192,
                            effort="medium", fallback=True)
        self.addCleanup(self.model.close)
        self.assertEqual(constructor.call_args.kwargs["max_retries"], 0)

    def enter_patch(self):
        sdk = patch("anthropic.Anthropic", new_callable=MagicMock)
        self.addCleanup(sdk.stop)
        return sdk.start()

    def test_fallback_consumes_only_final_text_and_never_sends_path(self):
        self.stream.get_final_message.return_value = SimpleNamespace(stop_reason="end_turn", content=[
            SimpleNamespace(type="text", text='{"partial"'),
            SimpleNamespace(type="fallback"),
            SimpleNamespace(type="text", text='{"ok":true}'),
        ])
        with patch.object(Path, "open", mock_open(read_data=b"fixture")):
            value = self.model.complete("metadata", "system", {"input": {}}, Path("/private/source.png"))
        self.assertEqual(value, {"ok": True})
        params = self.client.beta.messages.stream.call_args.kwargs
        self.assertEqual(params["fallbacks"], "default")
        self.assertEqual(params["model"], DEFAULT_MODEL)
        image, text = params["messages"][0]["content"]
        self.assertEqual(image["source"]["media_type"], "image/png")
        self.assertNotIn("source.png", str((image, text)))

    def test_refusal_and_truncation_are_not_parsed(self):
        for reason, exc_type in [("refusal", Rejected), ("max_tokens", Invalid)]:
            self.stream.get_final_message.return_value = SimpleNamespace(stop_reason=reason)
            with self.assertRaises(exc_type):
                self.model.complete("additional_info", "system", {"input": {}}, None)
