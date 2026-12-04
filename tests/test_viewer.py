import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from huawei_annotator.__main__ import PROJECT, main

from huawei_annotator.checkpoints import write_json, write_jsonl
from huawei_annotator.prompts import PROMPTS
from huawei_annotator.viewer import build_viewer, make_context


class ViewerTests(unittest.TestCase):
    def test_viewer_contains_image_annotations_models_and_prompts(self):
        root = Path(tempfile.mkdtemp(prefix=".offline-viewer-", dir=Path(__file__).resolve().parent))
        images = root / "images"
        image = images / "scene" / "menu" / "example.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"viewer fixture")
        output = root / "output"
        output.mkdir()
        sid = "scene/menu/example.png"
        write_json(output / "manifest.json", {"sample_ids": [sid]})
        write_jsonl(output / "metadata.jsonl", [{
            "sample_id": sid, "lang": {"src": ["en"], "tgt": "zh"},
            "domain": "Scene/Menu_Retail", "summary": "图中是一份菜单，标价为 7 美元。",
        }])
        write_jsonl(output / "macro_blocks.jsonl", [{
            "sample_id": sid, "macro_id": "M1", "src": "Price 7 USD",
            "tgt": "价格 7 美元", "ps": "",
        }])
        write_jsonl(output / "propositions.jsonl", [{
            "sample_id": sid, "macro_id": "M1", "pros_id": "P1",
            "src": "Price 7 USD", "tgt": "价格 7 美元",
            "interp_score": 4, "tags": ["Strict_Num", "Strict_Unit"],
        }])
        write_jsonl(output / "additional_info.jsonl", [])
        api = {"provider": "hm_aigc", "model": "gpt-6.1-sol",
               "judge_model": "gpt-6.1-judge", "model_agent": "yibu"}
        path = build_viewer(output, image_root=images, context=make_context(PROMPTS, api))
        html = path.read_text(encoding="utf-8")
        self.assertTrue(html.startswith("<!doctype html>"))
        self.assertNotIn("__VIEWER_DATA__", html)
        self.assertIn(sid, html)
        self.assertIn("gpt-6.1-sol", html)
        self.assertIn("gpt-6.1-judge", html)
        self.assertIn("图中是一份菜单，标价为 7 美元。", html)
        self.assertNotIn("摘要必保", html)
        self.assertIn("Strict_Num", html)
        self.assertTrue((output / "viewer_manifest.json").is_file())
        data = json.loads((output / "viewer_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(data["missing_images"], [])

    def test_cli_viewer_regenerates_html_from_run_manifest(self):
        root = Path(tempfile.mkdtemp(prefix=".offline-viewer-cli-",
                                    dir=PROJECT / "output" / "tests"))
        images = root / "images" / "nested"
        image = images / "sample.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"viewer fixture")
        output = root / "run"
        output.mkdir()
        sid = "nested/sample.png"
        relative_images = (root / "images").relative_to(PROJECT).as_posix()
        write_json(output / "manifest.json", {
            "sample_ids": [sid],
            "config": {"images": relative_images},
        })
        write_jsonl(output / "metadata.jsonl", [{
            "sample_id": sid, "lang": {"src": ["en"], "tgt": "zh"},
            "domain": "Scene/UI_Screenshot",
        }])
        api = {"provider": "hm_aigc", "model": "gpt-6.1-sol",
               "judge_model": "gpt-6.1-sol", "model_agent": "yibu"}
        write_json(output / "run_context.json", make_context(PROMPTS, api))
        with patch("builtins.print"):
            self.assertEqual(main(["viewer", "--run", str(output)]), 0)
        self.assertTrue((output / "viewer.html").is_file())
        self.assertIn(sid, (output / "viewer.html").read_text(encoding="utf-8"))
