from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from huawei_annotator.bundle import freeze
from huawei_annotator.pipeline import Pipeline, run
from huawei_annotator.prompts import PROMPTS
from huawei_annotator.schema import STAGES, validate_links


class SequenceModel:
    def __init__(self, responses):
        self.responses = deepcopy(responses)
        self.calls = []

    def complete(self, stage, system, payload, image):
        self.calls.append((stage, deepcopy(payload)))
        return self.responses[stage].pop(0)


class SourceGroundingTests(unittest.TestCase):
    def execute(self, name, block, propositions, *, reviews=None, repair=None):
        root = Path(tempfile.mkdtemp(prefix=".offline-source-", dir=Path(__file__).resolve().parent))
        image = root / "comic.png"
        image.write_bytes(b"offline image fixture")
        responses = {
            "metadata": [{"lang": {"src": ["ko"], "tgt": "zh"}, "domain": "Scene/UI_Screenshot",
                          "summary": "图中是一张界面截图，显示菜单与价格。"}],
            "summary_review": [{"issues": []}],
            "macro_blocks": [{"macro_blocks": [block]}],
            "macro_review": reviews or [{"reviewed_macro_ids": ["M1"], "issues": [], "transcription_checks": []}],
            "propositions": [{"propositions": [value]} for value in propositions],
            "coverage": [{"reviewed_macro_ids": ["M1"], "issues": []}],
            "additional_info": [{"additional_info": []}],
        }
        if repair is not None:
            responses["macro_repair"] = [{"macro_blocks": [{"macro_id": "M1", **repair}]}]
        model = SequenceModel(responses)
        samples = run([image], root / name, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None, generate_html=False)
        self.assertEqual(set(samples[0].records), set(STAGES), samples[0].events)
        validate_links(samples[0].records)
        return samples, model, root / name

    @staticmethod
    def proposition(src, tgt):
        return {"src": src, "tgt": tgt, "interp_score": 2, "tags": []}

    def test_visual_description_in_src_is_regenerated(self):
        block = {"src": "", "tgt": "", "ps": "气泡中有企鹅和鱼，两者之间有红叉。"}
        bad = self.proposition("A thought bubble shows a penguin and a fish.", block["ps"])
        good = self.proposition("", block["ps"])
        samples, model, output = self.execute("visual", block, [bad, good])
        calls = [payload for stage, payload in model.calls if stage == "propositions"]
        self.assertEqual(calls[1]["previous_error"]["code"], "source")
        row = json.loads((output / "propositions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["src"], "")
        self.assertEqual(freeze(samples, 1)["version"], 10)

    def test_korean_source_cannot_be_replaced_by_english(self):
        block = {"src": "메뉴", "tgt": "菜单", "ps": ""}
        samples, model, output = self.execute("korean", block,
                                             [self.proposition("Menu", "菜单"), self.proposition("메뉴", "菜单")])
        row = samples[0].records["propositions"][0]
        self.assertEqual(row["src"], "메뉴")
        self.assertEqual(sum(stage == "propositions" for stage, _ in model.calls), 2)

    def test_macro_visual_caption_is_repaired_before_propositions(self):
        source = "A thought bubble shows a penguin and a fish, with a red X between them."
        bad = {"src": source, "tgt": "气泡中有企鹅、鱼和红叉。", "ps": ""}
        good = {"src": "", "tgt": "", "ps": bad["tgt"]}
        issues = [{"macro_id": "M1", "severity": "error", "reason": "画面描述误填原文",
                   "evidence": {"field": "src", "quote": source, "observed": "该区域只有图形，未见这句英文。"}}]
        reviews = [{"reviewed_macro_ids": ["M1"], "issues": issues, "transcription_checks": []},
                   {"reviewed_macro_ids": ["M1"], "issues": [], "transcription_checks": []}]
        samples, model, output = self.execute("macro_repair", bad, [self.proposition("", good["ps"])],
                                             reviews=reviews, repair=good)
        self.assertEqual(samples[0].records["macro_blocks"][0]["src"], "")
        self.assertEqual(samples[0].records["macro_blocks"][0]["ps"], good["ps"])
        self.assertEqual(sum(stage == "macro_repair" for stage, _ in model.calls), 1)
