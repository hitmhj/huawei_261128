from copy import deepcopy
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import export_checkpoints_html as exporter
from huawei_annotator import launcher
from huawei_annotator.config import PROJECT, load_control
from huawei_annotator.pipeline import Pipeline, run
from huawei_annotator.prompts import PROMPTS
from test_evolution import ToyModel


class CheckpointExportTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT / "output/tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=".offline-export-", dir=parent))
        self.images = self.root / "image"
        self.images.mkdir()
        paths = [self.images / "a.png", self.images / "b.png"]
        for path in paths:
            path.write_bytes(b"offline image fixture")
        self.run = self.root / "round_01"
        run(paths, self.run, Pipeline(ToyModel(), PROMPTS, {}, retries=0), workers=1,
            config={"api": {"model": "fixture-model"}}, image_root=self.images,
            progress=lambda _: None, generate_html=False)

    @staticmethod
    def report_data(path):
        html = path.read_text(encoding="utf-8")
        match = re.search(r'<script id="export-data" type="application/json">(.*?)</script>', html, re.S)
        return json.loads(match.group(1))

    def test_interactive_export_uses_txt_next_to_images_without_sdk(self):
        settings = deepcopy(load_control("settings"))
        settings["pipeline"].update(run_name=str(self.root.relative_to(PROJECT / "output")),
                                    image_dir=str(self.images.relative_to(PROJECT)))
        responses = ["y", "y", "y", "y", "y", "n", "0", "y"]
        before = {str(path): path.read_bytes() for path in self.run.rglob("*.json")}
        with patch.object(launcher, "load_settings", return_value=settings), \
                patch.object(launcher, "sdk_available", side_effect=AssertionError("SDK must not be called")), \
                patch("huawei_annotator.__main__.APIClient", side_effect=AssertionError("API must not be called")), \
                patch("builtins.input", side_effect=responses), patch("builtins.print"):
            self.assertEqual(launcher.main([]), 0)
        output = self.images / "checkpoint_preview.txt"
        data = self.report_data(output)
        self.assertEqual(set(data["samples"]), {"a.png", "b.png"})
        self.assertEqual(data["samples"]["a.png"]["image"], "a.png")
        self.assertNotIn("data:image", output.read_text(encoding="utf-8"))
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.run.rglob("*.json")})

    def test_export_filters_partial_checkpoints_and_requires_four_stages_on_request(self):
        props = self.run / "checkpoints/propositions"
        entries = {json.loads(path.read_text(encoding="utf-8"))["sample_id"]: path for path in props.glob("*.json")}
        failed = json.loads(entries["b.png"].read_text(encoding="utf-8"))
        failed["status"] = "failed"
        entries["b.png"].write_text(json.dumps(failed), encoding="utf-8")
        additional = self.run / "checkpoints/additional_info" / entries["a.png"].name
        additional.write_text(json.dumps({"status": "blocked"}), encoding="utf-8")
        output = self.images / "preview.html"
        args = ["--run", str(self.run), "--images", str(self.images), "--output", str(output)]
        with patch("builtins.print"):
            self.assertEqual(exporter.main(args), 0)
            self.assertEqual(set(self.report_data(output)["samples"]), {"a.png"})
            self.assertEqual(exporter.main([*args, "--require-additional"]), 0)
        self.assertEqual(self.report_data(output)["samples"], {})
