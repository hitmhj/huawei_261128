import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import collect_submission as collector
from huawei_annotator.__main__ import PROJECT
from huawei_annotator.pipeline import Pipeline, run
from huawei_annotator.prompts import PROMPTS
from test_evolution import ToyModel


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT / "output/tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=".offline-submission-", dir=parent))
        self.images = self.root / "image"
        self.images.mkdir()
        self.paths = [self.images / "a.png", self.images / "b.png"]
        for path in self.paths:
            path.write_bytes(b"offline image fixture")
        self.run_dir = self.root / "round_01"
        run(self.paths, self.run_dir, Pipeline(ToyModel(), PROMPTS, {}, retries=0), workers=1,
            config={"api": {"model": "fixture-model", "judge_model": "fixture-judge"}},
            image_root=self.images, progress=lambda _: None, generate_html=False)
        self.destination = self.root / "submission"

    def settings(self, run_name):
        return {"pipeline": {"output_root": str(self.root), "run_name": run_name,
                             "image_dir": str(self.images)}}

    def collect(self, **kwargs):
        with patch.object(collector, "load_settings", return_value=self.settings("round_01")):
            return collector.collect(destination=str(self.destination), **kwargs)

    def test_collects_stage_artifacts_report_and_readme(self):
        result = self.collect()
        self.assertEqual(result["source"], self.run_dir)
        for name in ("metadata.jsonl", "macro_blocks.jsonl", "propositions.jsonl",
                     "additional_info.jsonl", "manifest.json", "summary.json",
                     "checkpoint_preview.html", "readme.md"):
            self.assertTrue((self.destination / name).is_file(), name)
        self.assertEqual((self.destination / "metadata.jsonl").read_bytes(),
                         (self.run_dir / "metadata.jsonl").read_bytes())
        self.assertEqual(result["completed"], 2)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["missing"], [])

    def test_report_embeds_artifacts_without_images(self):
        self.collect()
        html = (self.destination / "checkpoint_preview.html").read_text(encoding="utf-8")
        self.assertNotIn("data:image", html)
        self.assertIn("a.png", html)
        self.assertIn("7 号出口", html)
        match = re.search(r'<script id="export-data" type="application/json">(.*?)</script>', html, re.S)
        data = json.loads(match.group(1))
        self.assertEqual(set(data["samples"]), {"a.png", "b.png"})
        self.assertEqual(data["samples"]["a.png"]["image"], "../image/a.png")
        self.assertEqual(data["required_stages"], 3)

    def test_readme_documents_source_fields_and_regeneration(self):
        self.collect()
        readme = (self.destination / "readme.md").read_text(encoding="utf-8")
        self.assertIn("round_01", readme)
        self.assertIn("fixture-model", readme)
        self.assertIn("summary", readme)
        self.assertIn("summary_required", readme)
        self.assertIn("不内嵌图片", readme)
        self.assertIn("collect_submission.py", readme)
        self.assertIn("完成 2 / 总数 2", readme)

    def test_missing_required_artifact_is_rejected(self):
        (self.run_dir / "propositions.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "缺少必要产物"):
            self.collect()
        self.assertFalse(self.destination.exists())

    def test_production_subdirectory_is_preferred(self):
        production = self.run_dir / "production"
        production.mkdir()
        for name in ("manifest.json", "metadata.jsonl", "macro_blocks.jsonl", "propositions.jsonl"):
            (production / name).write_bytes((self.run_dir / name).read_bytes())
        with patch.object(collector, "load_settings", return_value=self.settings("round_01")):
            self.assertEqual(collector.resolve_run(self.settings("round_01")), production)
            result = collector.collect(destination=str(self.destination))
        self.assertEqual(result["source"], production)
        self.assertEqual(result["missing"], ["additional_info.jsonl", "summary.json"])
        self.assertIn("缺失文件", (self.destination / "readme.md").read_text(encoding="utf-8"))

    def test_cli_reports_source_and_destination(self):
        with patch.object(collector, "load_settings", return_value=self.settings("round_01")), \
                patch("builtins.print") as printed:
            self.assertEqual(collector.main(["--dest", str(self.destination)]), 0)
        text = " ".join(str(call.args[0]) for call in printed.call_args_list if call.args)
        self.assertIn("收集来源", text)
        self.assertIn("目标目录", text)
        self.assertIn("checkpoint_preview.html", text)

    def test_cli_rejects_paths_outside_the_project(self):
        with patch.object(collector, "load_settings", return_value=self.settings("round_01")), \
                patch("sys.stderr"):
            self.assertEqual(collector.main(["--run", str(Path(tempfile.gettempdir()) / "elsewhere")]), 1)
