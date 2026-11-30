from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, Mock, mock_open, patch

from huawei_annotator.deepseek import BASE_URL, DEFAULT_DEEPSEEK_MODEL, DeepSeek, read_key
from huawei_annotator.model import Fatal, Rejected, RequestBudget
from huawei_annotator.schema import Invalid


class DeepSeekTests(unittest.TestCase):
    def setUp(self):
        self.constructor = self.start_patch(patch("openai.OpenAI", new_callable=MagicMock))
        self.transport = self.start_patch(patch("openai.DefaultHttpxClient", new_callable=MagicMock))
        self.start_patch(patch.dict("os.environ", {"DEEPSEEK_API_KEY": "offline-test-value"}))
        self.model = DeepSeek(model=DEFAULT_DEEPSEEK_MODEL, judge_model="test-judge", max_tokens=4096)
        self.addCleanup(self.model.close)
        self.complete = self.constructor.return_value.chat.completions.create

    def start_patch(self, p):
        mocked = p.start()
        self.addCleanup(p.stop)
        return mocked

    def reply(self, reason, content, refusal=None):
        self.complete.return_value = NS(choices=[NS(finish_reason=reason,
                                                    message=NS(content=content, refusal=refusal))])

    def test_vision_request_targets_official_endpoint(self):
        self.reply("stop", '{"domain":"Scene/Sign_Notice"}')
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertIn("domain", self.model.complete("metadata", "system", {}, Path("secretname.jpg")))
        self.assertEqual(self.constructor.call_args.kwargs["base_url"], BASE_URL)
        self.assertEqual(self.constructor.call_args.kwargs["max_retries"], 0)
        self.transport.assert_called_once_with(follow_redirects=False)
        kwargs = self.complete.call_args.kwargs
        self.assertEqual(kwargs["model"], "deepseek-flash")
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["messages"][1]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,dGVzdA==")
        self.assertNotIn("secretname.jpg", str(kwargs))

    def test_judge_uses_original_image_but_additional_info_does_not(self):
        self.reply("stop", '{"issues":[]}')
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertEqual(self.model.complete("coverage", "system", {}, Path("example.jpg")), {"issues": []})
        kwargs = self.complete.call_args.kwargs
        self.assertEqual(kwargs["model"], "test-judge")
        self.assertEqual(kwargs["messages"][1]["content"][0]["type"], "image_url")
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            for stage, expected_model in [("macro_review", "test-judge"), ("transcription_review", "test-judge"), ("macro_repair", DEFAULT_DEEPSEEK_MODEL)]:
                self.model.complete(stage, "system", {}, Path("example.jpg"))
                kwargs = self.complete.call_args.kwargs
                self.assertEqual(kwargs["model"], expected_model)
                self.assertEqual(kwargs["messages"][1]["content"][0]["type"], "image_url")
        self.model.complete("additional_info", "system", {}, None)
        self.assertIsInstance(self.complete.call_args.kwargs["messages"][1]["content"], str)

    def test_rejects_blank_truncated_and_filtered_responses(self):
        for reason, content, code, cls in [("stop", "  ", "json", Invalid),
                                           ("length", '{"cut":', "truncated", Invalid),
                                           ("content_filter", None, "refusal", Rejected)]:
            with self.subTest(reason=reason):
                self.reply(reason, content)
                with self.assertRaises(cls) as ctx:
                    self.model.complete("additional_info", "system", {}, None)
                self.assertEqual(ctx.exception.code, code)

    def test_http_error_does_not_expose_response_body(self):
        import openai
        for status, cls in [(401, Fatal), (429, Invalid), (413, Rejected)]:
            response = NS(status_code=status, request=Mock(), headers={})
            self.complete.side_effect = openai.APIStatusError("sensitive response", response=response, body={})
            with self.subTest(status=status), self.assertRaisesRegex(cls, str(status)) as ctx:
                self.model.complete("additional_info", "system", {}, None)
            self.assertNotIn("sensitive response", str(ctx.exception))

    def test_missing_key_does_not_create_client(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}), patch(
            "huawei_annotator.deepseek.KEY_FILE", Path("missing-credential-test") / "key",
        ):
            with self.assertRaisesRegex(Fatal, "not configured"):
                read_key()


class BudgetTests(unittest.TestCase):
    def test_shared_hard_budget_across_workers(self):
        backend = Mock()
        model = RequestBudget(backend, 3)

        def call(_):
            try:
                model.complete("metadata", "system", {}, None)
                return True
            except Rejected as exc:
                self.assertEqual(exc.code, "budget")
                return False

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sum(pool.map(call, range(12))), 3)
        self.assertEqual(backend.complete.call_count, 3)
