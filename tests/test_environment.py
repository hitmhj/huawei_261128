from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from huawei_annotator.environment import load_sdk, main
from huawei_annotator.launcher import sdk_available
from huawei_annotator.schema import Invalid


class EnvironmentTests(unittest.TestCase):
    def test_checks_callable_without_sending_request(self):
        sdk = SimpleNamespace(aigc_managed=Mock())
        modules = [SimpleNamespace(), SimpleNamespace(hm_aigc=sdk)]
        with patch("huawei_annotator.environment.importlib.import_module", side_effect=modules):
            self.assertIs(load_sdk(), sdk)
        sdk.aigc_managed.assert_not_called()

    def test_missing_sdk_is_reported_without_exception_details(self):
        with patch("huawei_annotator.environment.importlib.import_module",
                   side_effect=ImportError("private initialization details")):
            with self.assertRaises(RuntimeError) as error:
                load_sdk()
        self.assertNotIn("private initialization details", str(error.exception))

    def test_sdk_with_missing_method_is_rejected(self):
        with patch("huawei_annotator.environment.importlib.import_module", return_value=SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, "aigc_managed"):
                load_sdk()

    def test_environment_check_returns_failure(self):
        with patch("huawei_annotator.environment.load_sdk", side_effect=RuntimeError("missing SDK")):
            self.assertEqual(main(), 1)

    def test_launcher_uses_real_import_check(self):
        with patch("huawei_annotator.launcher.load_sdk", side_effect=RuntimeError("missing SDK")):
            with self.assertRaises(Invalid):
                sdk_available()
