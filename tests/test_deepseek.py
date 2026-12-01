from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, mock_open, patch
from urllib.error import HTTPError

from huawei_annotator.api_client import APIClient, read_credential
from huawei_annotator.config import load_control
from huawei_annotator.model import Fatal, Rejected, RequestBudget
from huawei_annotator.schema import Invalid


class APIClientTests(unittest.TestCase):
    def setUp(self):
        self.settings = deepcopy(load_control("settings")["api"])
        self.settings.update(provider="openai_compatible", response_format={"type": "json_object"},
                            extra_body={"thinking": {"type": "disabled"}})
        self.env = patch.dict("os.environ", {"DEEPSEEK_API_KEY": "offline-test-value"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.model = APIClient(self.settings)
        self.addCleanup(self.model.close)
        self.request = Mock()
        self.model._request = self.request

    def reply(self, reason, content, refusal=None):
        self.request.return_value = {"choices": [{"finish_reason": reason,
                                                   "message": {"content": content, "refusal": refusal}}]}

    def test_vision_request_uses_config_and_never_sends_filename(self):
        self.reply("stop", '{"domain":"Scene/Sign_Notice"}')
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertIn("domain", self.model.complete("metadata", "system", {}, Path("secretname.jpg")))
        body = self.request.call_args.args[0]
        self.assertEqual(body["model"], self.settings["model"])
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["messages"][1]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,dGVzdA==")
        self.assertNotIn("secretname.jpg", str(body))

    def test_judges_use_original_image_but_additional_info_does_not(self):
        self.reply("stop", '{"issues":[]}')
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertEqual(self.model.complete("coverage", "system", {}, Path("example.jpg")), {"issues": []})
        body = self.request.call_args.args[0]
        self.assertEqual(body["model"], self.settings["judge_model"])
        self.assertEqual(body["messages"][1]["content"][0]["type"], "image_url")
        self.model.complete("additional_info", "system", {}, None)
        self.assertIsInstance(self.request.call_args.args[0]["messages"][1]["content"], str)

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
        for status, cls in [(401, Fatal), (429, Invalid), (413, Rejected)]:
            self.request.side_effect = HTTPError("https://example.invalid", status, "sensitive response", {}, None)
            with self.subTest(status=status), self.assertRaisesRegex(cls, str(status)) as ctx:
                self.model.complete("additional_info", "system", {}, None)
            self.assertNotIn("sensitive response", str(ctx.exception))

    def test_missing_key_does_not_create_client(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}):
            with self.assertRaisesRegex(Fatal, "not configured"):
                read_credential(self.settings, Path("missing-credential-test"))


    def test_hm_aigc_uses_configured_account_agent_and_vision_message(self):
        settings = deepcopy(self.settings)
        settings.update(provider="hm_aigc", sub_account_name="一", model_agent="yibu")
        client = APIClient(settings)
        self.addCleanup(client.close)
        fake = Mock()
        fake.aigc_managed.return_value = {"choices": [{"finish_reason": "stop",
                                                       "message": {"content": '{"ok":true}'}}]}
        client._aigc = fake
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertEqual(client.complete("metadata", "system prompt", {"input": {}},
                                             Path("private-name.png")), {"ok": True})
        kwargs = fake.aigc_managed.call_args.kwargs
        self.assertEqual(kwargs["sub_account_name"], "一")
        self.assertEqual(kwargs["model_agent"], "yibu")
        self.assertEqual(kwargs["timeout"], settings["timeout_seconds"])
        content = kwargs["req_data"]["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertIn("system prompt", content[0]["text"])
        self.assertEqual(content[1]["type"], "image_url")
        self.assertNotIn("private-name.png", str(kwargs))

    def test_hm_aigc_requires_an_account_before_importing_provider(self):
        settings = deepcopy(self.settings)
        settings.update(provider="hm_aigc", sub_account_name="")
        client = APIClient(settings)
        self.addCleanup(client.close)
        with self.assertRaisesRegex(Fatal, "sub_account_name"):
            client._request({"model": settings["model"], "messages": []})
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
