from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from huawei_annotator import launcher
from huawei_annotator.config import load_control, PROJECT
from huawei_annotator.schema import Invalid


class LauncherTests(unittest.TestCase):
    def test_default_always_uses_single_settings_file(self):
        with patch.object(launcher, "launch", return_value=0) as launch, \
                patch("builtins.input", return_value="n"), \
                patch.object(Path, "exists", return_value=True):
            self.assertEqual(launcher.main([]), 0)
        launch.assert_called_once_with("configs/settings.json")

    def test_export_action_skips_annotation(self):
        with patch.object(launcher, "launch") as annotate, \
                patch.object(launcher, "export_report", return_value=0) as report:
            self.assertEqual(launcher.main(["--action", "export"]), 0)
        annotate.assert_not_called()
        report.assert_called_once_with("configs/settings.json")

    def test_start_menu_can_choose_submission(self):
        with patch.object(launcher, "launch") as annotate, \
                patch.object(launcher, "export_report") as report, \
                patch.object(launcher, "collect_submission", return_value=0) as collect, \
                patch("builtins.input", side_effect=["n", "y"]):
            self.assertEqual(launcher.main([]), 0)
        annotate.assert_not_called()
        report.assert_not_called()
        collect.assert_called_once_with("configs/settings.json")

    def test_submission_action_skips_annotation_and_export(self):
        with patch.object(launcher, "launch") as annotate, \
                patch.object(launcher, "export_report") as report, \
                patch.object(launcher, "collect_submission", return_value=0) as collect:
            self.assertEqual(launcher.main(["--action", "submission"]), 0)
        annotate.assert_not_called()
        report.assert_not_called()
        collect.assert_called_once_with("configs/settings.json")

    def test_start_menu_can_choose_checkpoint_export(self):
        with patch("builtins.input", return_value="y"), \
                patch.object(launcher, "launch") as annotate, \
                patch.object(launcher, "export_report", return_value=0) as report:
            self.assertEqual(launcher.main([]), 0)
        annotate.assert_not_called()
        report.assert_called_once_with("configs/settings.json")

    def setUp(self):
        self.settings = deepcopy(load_control("settings"))
        self.settings["api"]["sub_account_name"] = "offline-account"

    def launch(self, answers, count=4, output_exists=False, result=0, bundle=None, html="y", upstream="n"):
        images = PROJECT / "image"
        output = PROJECT / "output" / "launcher_test"
        paths = [images, output]
        if upstream == "y":
            paths.append(PROJECT / "output" / "old_run" / "round_01")
        if bundle is not None:
            paths.append(bundle)
        responses = iter(answers)
        def reply(prompt):
            if "是否生成 HTML" in prompt:
                return html
            if "是否复用另一个旧运行" in prompt:
                return upstream
            return next(responses)
        with patch.object(launcher, "load_settings", return_value=self.settings), \
                patch.object(launcher, "sdk_available"), \
                patch.object(launcher, "confirm_path", side_effect=paths), \
                patch.object(launcher, "discover", return_value=[images / f"{n}.png" for n in range(count)]), \
                patch.object(Path, "exists", return_value=output_exists), \
                patch.object(Path, "is_dir", return_value=True), \
                patch("builtins.input", side_effect=reply), \
                patch.object(launcher, "run_cli", return_value=result) as run:
            code = launcher.launch("configs/settings.json")
        return code, run

    def test_evolve_dispatches_threshold_and_unlimited_budgets(self):
        code, run = self.launch(["y", "4", "2", "2", "3", "3", "0.9", "y"])
        self.assertEqual(code, 0)
        args = run.call_args.args[0]
        self.assertIn("evolve", args)
        self.assertEqual(args[args.index("--min-pass-rate") + 1], "0.9")
        self.assertEqual(args[args.index("--max-requests") + 1], "0")
        self.assertEqual(args[args.index("--production-max-requests") + 1], "0")
        self.assertIn("--fresh", args)
        self.assertNotIn("--no-html", args)

    def test_upstream_reuse_is_forwarded_as_a_new_run(self):
        code, run = self.launch(["y", "", "", "", "", "", "", "y"], upstream="y")
        self.assertEqual(code, 0)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--reuse-upstream-from") + 1],
                         str(PROJECT / "output/old_run/round_01"))

    def test_no_html_is_forwarded_to_evolve(self):
        code, run = self.launch(["y", "", "", "", "", "", "", "y"], html="n")
        self.assertEqual(code, 0)
        self.assertIn("--no-html", run.call_args.args[0])

    def test_budgets_are_always_unlimited_without_asking(self):
        self.settings["pipeline"]["max_requests"] = 96
        self.settings["pipeline"]["production_max_requests"] = 1000
        code, run = self.launch(["y", "", "", "", "", "", "", "y"])
        self.assertEqual(code, 0)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--max-requests") + 1], "0")
        self.assertEqual(args[args.index("--production-max-requests") + 1], "0")

    def test_no_html_is_forwarded_to_seed_and_produce(self):
        code, run = self.launch(["n", "n", "", "", "", "", "y"], html="n")
        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIn("--no-html", call.args[0])

    def test_no_cycles_seeds_once_then_produces(self):
        code, run = self.launch(["n", "n", "", "", "", "", "y"])
        self.assertEqual(code, 0)
        self.assertEqual(run.call_count, 2)
        seed, production = [call.args[0] for call in run.call_args_list]
        self.assertIn("seed", seed)
        self.assertIn("produce", production)
        self.assertEqual(production[production.index("--prompt-bundle") + 1],
                         str(PROJECT / "output/launcher_test/seed/prompt_bundle.json"))

    def test_final_no_makes_no_api_calls(self):
        code, run = self.launch(["y", "", "", "", "", "", "", "n"])
        self.assertEqual(code, 0)
        run.assert_not_called()

    def test_seed_failure_stops_production(self):
        code, run = self.launch(["n", "n", "", "", "", "", "y"], result=2)
        self.assertEqual(code, 2)
        self.assertEqual(run.call_count, 1)
        self.assertIn("seed", run.call_args.args[0])

    def test_existing_bundle_runs_production_only(self):
        bundle = PROJECT / "output/previous/prompt_bundle.json"
        with patch.object(launcher, "load_bundle") as load:
            code, run = self.launch(["n", "y", "", "", "y"], bundle=bundle)
        self.assertEqual(code, 0)
        load.assert_called_once_with(bundle)
        self.assertEqual(run.call_count, 1)
        self.assertIn("produce", run.call_args.args[0])
        self.assertEqual(run.call_args.args[0][run.call_args.args[0].index("--max-requests") + 1], "0")

    def test_declining_resume_stops_before_dispatch(self):
        code, run = self.launch(["y", "", "", "", "", "", "", "n"], output_exists=True)
        self.assertEqual(code, 0)
        run.assert_not_called()

    def test_too_few_images_stops_before_dispatch(self):
        with self.assertRaises(Invalid):
            self.launch(["y", "", ""], count=3)

    def test_resume_does_not_pass_fresh(self):
        code, run = self.launch(["y", "", "", "", "", "", "", "y", "y"],
                                output_exists=True)
        self.assertEqual(code, 0)
        self.assertNotIn("--fresh", run.call_args.args[0])

    def test_yes_no_reprompts_and_accepts_defaults(self):
        with patch("builtins.input", side_effect=["maybe", "YES", ""]):
            self.assertTrue(launcher.yes_no("确认"))
            self.assertFalse(launcher.yes_no("确认", False))

    def test_account_placeholder_is_rejected(self):
        self.settings["api"]["sub_account_name"] = "填写你的华为账号"
        with self.assertRaises(Invalid):
            launcher.validate_api(self.settings["api"])
