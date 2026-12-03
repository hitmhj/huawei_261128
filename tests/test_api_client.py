from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, mock_open, patch

from huawei_annotator.api_client import APIClient
from huawei_annotator.config import load_control
from huawei_annotator.model import Fatal, Rejected, RequestBudget
from huawei_annotator.schema import Invalid


class APIClientTests(unittest.TestCase):
    def setUp(self):
        self.settings = deepcopy(load_control("settings")["api"])
        self.settings.update(sub_account_name="offline-account", judge_model="judge-model")
        self.model = APIClient(self.settings)
        self.addCleanup(self.model.close)
        self.aigc = Mock()
        self.model._aigc = self.aigc

    def reply(self, reason, content, refusal=None):
        self.aigc.aigc_managed.return_value = {
            "choices": [{"finish_reason": reason,
                         "message": {"content": content, "refusal": refusal}}]
        }

    def test_vision_request_uses_hm_aigc_and_hides_filename(self):
        self.reply("stop", '{"domain":"Scene/Sign_Notice"}')
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertIn("domain", self.model.complete(
                "metadata", "system prompt", {"input": {}}, Path("private-name.jpg")))
        kwargs = self.aigc.aigc_managed.call_args.kwargs
        self.assertEqual(kwargs["model_agent"], "yibu")
        self.assertEqual(kwargs["sub_account_name"], "offline-account")
        self.assertEqual(kwargs["model"], "gpt-6.1-sol")
        self.assertEqual(kwargs["timeout"], 300)
        content = kwargs["req_data"]["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertIn("system prompt", content[0]["text"])
        self.assertEqual(
            content[1]["image_url"]["url"], "data:image/jpeg;base64,dGVzdA==")
        self.assertNotIn("private-name.jpg", str(kwargs))

    def test_judge_uses_judge_model_and_extra_info_is_text_only(self):
        self.reply("stop", '{"issues":[]}')
        with patch.object(Path, "open", mock_open(read_data=b"test")):
            self.assertEqual(self.model.complete(
                "coverage", "system", {}, Path("example.jpg")), {"issues": []})
        kwargs = self.aigc.aigc_managed.call_args.kwargs
        self.assertEqual(kwargs["model"], "judge-model")
        self.assertEqual(kwargs["req_data"]["messages"][0]["content"][1]["type"],
                         "image_url")
        self.model.complete("additional_info", "system", {}, None)
        kwargs = self.aigc.aigc_managed.call_args.kwargs
        self.assertEqual(len(kwargs["req_data"]["messages"][0]["content"]), 1)

    def test_rejects_blank_truncated_and_filtered_responses(self):
        for reason, content, code, cls in [
            ("stop", "  ", "json", Invalid),
            ("length", '{"cut":', "truncated", Invalid),
            ("content_filter", None, "refusal", Rejected),
        ]:
            with self.subTest(reason=reason):
                self.reply(reason, content)
                with self.assertRaises(cls) as ctx:
                    self.model.complete("additional_info", "system", {}, None)
                self.assertEqual(ctx.exception.code, code)

    def test_account_is_required(self):
        settings = deepcopy(self.settings)
        settings["sub_account_name"] = ""
        with self.assertRaisesRegex(Fatal, "sub_account_name"):
            APIClient(settings)


class BudgetTests(unittest.TestCase):
    def test_unlimited_budget_counts_parallel_requests(self):
        backend = Mock()
        model = RequestBudget(backend, None)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: model.complete("metadata", "system", {}, None), range(100)))
        self.assertEqual(backend.complete.call_count, 100)
        self.assertEqual(model.used, 100)
        self.assertIsNone(model.remaining)
        self.assertFalse(model.exhausted)

    def test_zero_cli_limit_overrides_a_finite_configured_limit(self):
        from huawei_annotator.__main__ import parser, pick, request_limit
        args = parser().parse_args(["evolve", "--max-requests", "0"])
        self.assertIsNone(request_limit(pick(args, "max_requests", 96)))
        self.assertIsNone(request_limit(None))
        self.assertEqual(request_limit(96), 96)
        for value in (-1, True, "null", 1.5):
            with self.assertRaises(Invalid):
                request_limit(value)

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
