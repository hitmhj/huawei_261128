import json
import os
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from huawei_annotator.__main__ import PROJECT, validate_output
from huawei_annotator.bundle import apply_lessons, collect_lessons, freeze, load_bundle, load_lessons
from huawei_annotator.model import Rejected
from huawei_annotator.pipeline import Pipeline, Sample, discover, parse_review, parse_transcription_review, run, seed_sample, write_json
from huawei_annotator.prompts import PROMPTS
from huawei_annotator.schema import Invalid, STAGES

META = {"lang": {"src": ["en", "ja"], "tgt": "zh"}, "domain": "Scene/Sign_Notice",
        "summary": "图中是一张菜单，标价为 7 美元。"}
BLOCKS = {"macro_blocks": [{"src": "Open at 9.", "tgt": "9 点开放。", "ps": ""},
                           {"src": "Except Sunday.", "tgt": "星期日除外。", "ps": ""}]}


def macro_error(mid, reason, *, field="src", quote="Except Sunday."):
    return {"macro_id": mid, "reason": reason, "severity": "error",
            "evidence": {"field": field, "quote": quote, "observed": "原图标牌可见对应文字"}}


class FakeModel:
    def __init__(self):
        self.calls = Counter()
        self.payloads = []

    def complete(self, stage, system, payload, image):
        data = payload["input"]
        mid = data.get("macro_block", {}).get("macro_id")
        key = (stage, image.name if image else None, mid)
        self.calls[key] += 1
        n = self.calls[key]
        self.payloads.append((stage, image, payload, system))
        if stage == "metadata":
            if image.name == "refused.webp":
                raise Rejected("refusal", "test refusal")
            if image.name == "broken.JPG" or n == 1:
                return {**META, "domain": "Unknown"}
            return META
        if stage == "summary_review":
            return {"issues": []}
        if stage == "macro_blocks":
            return BLOCKS
        if stage == "macro_review":
            return {"reviewed_macro_ids": [row["macro_id"] for row in data["macro_blocks"]], "issues": [], "transcription_checks": []}
        if stage == "propositions":
            if mid == "M1" and n == 1:
                return {"propositions": [{"src": "Open at 9.", "tgt": "9 点开放。",
                                          "interp_score": 4, "tags": ["Core"]}]}
            if "coverage_feedback" in payload:
                assert data["related_blocks"][0]["macro_id"] == "M2"
                return {"propositions": [{"src": "Open at 9.\nExcept Sunday.", "tgt": "除星期日外，9 点开放。",
                                          "interp_score": 4, "tags": ["Strict_Num", "Strict_Neg_Logic"]}]}
            b = data["macro_block"]
            return {"propositions": [{"src": b["src"], "tgt": b["tgt"], "interp_score": 4, "tags": []}]}
        if stage == "coverage":
            if "星期日" not in data["propositions"][0]["tgt"]:
                return {"reviewed_macro_ids": ["M1", "M2"], "issues": [{"macro_id": "M1", "related_macro_ids": ["M2"], "kind": "coverage", "reason": "遗漏例外"}]}
            return {"reviewed_macro_ids": ["M1", "M2"], "issues": []}
        if n == 1:
            return {"additional_info": [{"macro_id": "M1", "pros_id": "P2", "output": "Wrong parent"}]}
        return {"additional_info": [{"macro_id": "M1", "pros_id": "", "output": "全图相关补充。"}]}


class OfflinePipelineTests(unittest.TestCase):
    def test_skip_html_then_resume_with_html_preserves_checkpoints(self):
        from huawei_annotator.__main__ import main
        target = PROJECT / "output/tests" / self.root.name / "optional_html"
        target.parent.mkdir(parents=True, exist_ok=True)
        config = {"images": self.images.relative_to(PROJECT).as_posix()}
        run([self.images / "good.png"], target, Pipeline(FakeModel(), PROMPTS, {}, retries=1),
            workers=1, config=config, image_root=self.images, progress=lambda _: None, generate_html=False)
        self.assertFalse((target / "viewer.html").exists())
        self.assertTrue((target / "run_context.json").is_file())
        self.assertTrue((target / "propositions.jsonl").is_file())
        self.assertEqual(main(["viewer", "--run", str(target)]), 0)
        self.assertTrue((target / "viewer.html").is_file())
        second = FakeModel()
        run([self.images / "good.png"], target, Pipeline(second, PROMPTS, {}, retries=1),
            workers=1, config=config, image_root=self.images, progress=lambda _: None, resume=True,
            generate_html=True)
        self.assertEqual(sum(second.calls.values()), 0)

    @classmethod
    def setUpClass(cls):
        # Keep the small fixtures in the project so verification never needs a delete operation.
        cls.root = Path(tempfile.mkdtemp(prefix=".offline-", dir=Path(__file__).resolve().parent))
        cls.images = cls.root / "images"
        cls.images.mkdir()
        for name in ("good.png", "broken.JPG", "refused.webp", "ignore.txt"):
            (cls.images / name).write_bytes(b"offline fixture")

    def test_sample_and_discovery_are_deterministic_and_flat(self):
        images = discover(self.images)
        self.assertEqual([p.name for p in images], ["broken.JPG", "good.png", "refused.webp"])
        self.assertEqual(seed_sample(images, 2, 13), seed_sample(reversed(images), 2, 13))
        nest = self.root / "nested"
        (nest / "subdir").mkdir(parents=True)
        (nest / "subdir" / "nested.png").write_bytes(b"offline fixture")
        found = discover(nest)
        self.assertEqual([path.relative_to(nest).as_posix() for path in found], ["subdir/nested.png"])

    def test_seed_and_production_with_repair_and_failed_samples(self):
        model = FakeModel()
        root = self.root / "seed"
        samples = run(discover(self.images), root, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=2, config={}, progress=lambda _: None)
        self.assertEqual(validate_output(root), dict(zip(STAGES, [1, 2, 2, 1])))
        self.assertEqual(model.calls[("metadata", "broken.JPG", None)], 2)
        self.assertEqual(model.calls[("metadata", "refused.webp", None)], 1)
        self.assertEqual(model.calls[("propositions", "good.png", "M1")], 3)
        self.assertEqual(model.calls[("propositions", "good.png", "M2")], 1)
        self.assertEqual(model.calls[("coverage", "good.png", None)], 2)
        self.assertIsNone(json.loads((root / "additional_info.jsonl").read_text(encoding="utf-8"))["pros_id"])
        events = [json.loads(line) for line in (root / "failures.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(events), 8)
        self.assertFalse(any("sample_id" in json.dumps(p) for _, _, p, _ in model.payloads))

        path = root / "prompt_bundle.json"
        write_json(path, freeze(samples, 2))
        bundle, digest = load_bundle(path)
        self.assertEqual(len(digest), 64)
        self.assertEqual(bundle["error_counts"]["propositions"], {"coverage": 1, "tags": 1})
        new_model = FakeModel()
        fresh = self.root / "new.png"
        fresh.write_bytes(b"offline fixture")
        new_pipeline = Pipeline(new_model, bundle["prompts"], bundle["examples"], retries=1)
        run([fresh], self.root / "production", new_pipeline, workers=1, config={}, progress=lambda _: None)
        self.assertIn("few_shot", new_model.payloads[0][2])
        self.assertIn("归纳的纠错规则", new_model.payloads[0][3])
        current_model = FakeModel()
        current = Pipeline(current_model, bundle["prompts"], bundle["examples"], retries=1)
        current.apply("metadata", Sample(self.images / "good.png"))
        self.assertNotIn("few_shot", current_model.payloads[0][2])

    def test_nested_image_run_preserves_relative_path_and_writes_viewer(self):
        image_root = self.root / "nested_run_images"
        image = image_root / "scene" / "nested.png"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"offline fixture")
        target = self.root / "nested_run_output"
        samples = run([image], target, Pipeline(FakeModel(), PROMPTS, {}, retries=1),
                      workers=1, config={}, image_root=image_root,
                      progress=lambda _: None)
        self.assertEqual(samples[0].sid, "scene/nested.png")
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["sample_ids"], ["scene/nested.png"])
        rows = [json.loads(line) for line in (target / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["sample_id"], "scene/nested.png")
        self.assertTrue((target / "viewer.html").is_file())
        self.assertIn("scene/nested.png", (target / "viewer.html").read_text(encoding="utf-8"))
        progress = (target / "progress.log").read_text(encoding="utf-8")
        self.assertIn("运行开始", progress)
        self.assertIn("阶段 元数据 进度 1/1", progress)
        self.assertIn("状态=通过", progress)
        self.assertIn("样本=scene/nested.png", progress)
        self.assertIn("运行完成", progress)
        reuse_model = FakeModel()
        reused = run([image], self.root / "nested_run_reuse",
                     Pipeline(reuse_model, PROMPTS, {}, retries=1), workers=1,
                     config={}, image_root=image_root, progress=lambda _: None,
                     reuse={samples[0].sid: samples[0]})
        self.assertEqual(reuse_model.calls, {})
        self.assertEqual(reused[0].sid, "scene/nested.png")
    def test_coverage_failure_blocks_additional_info(self):
        class NeverPass(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "coverage":
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": [{"macro_id": "M1", "related_macro_ids": ["M2"], "kind": "coverage", "reason": "unresolved"}]}
                return super().complete(stage, system, payload, image)

        s = Sample(self.images / "good.png")
        pipeline = Pipeline(NeverPass(), PROMPTS, {}, retries=1)
        for stage in STAGES:
            pipeline.apply(stage, s)
        self.assertNotIn("propositions", s.records)
        self.assertNotIn("additional_info", s.records)
        self.assertEqual(s.events[-2]["code"], "coverage")
        self.assertEqual(s.events[-1]["status"], "blocked")

    def test_unsupported_number_role_is_repaired_and_learned(self):
        class UnsupportedNumber(FakeModel):
            def complete(self, stage, system, payload, image):
                data = payload["input"]
                if stage == "macro_blocks":
                    return {"macro_blocks": [{"src": "7", "tgt": "7", "ps": ""}, BLOCKS["macro_blocks"][1]]}
                if stage == "propositions" and data["macro_block"]["macro_id"] == "M1":
                    value = "标牌上的数字 7" if "coverage_feedback" in payload else "7 是 2 号线"
                    self.calls[(stage, "M1")] += 1
                    return {"propositions": [{"src": "7", "tgt": value, "interp_score": 4, "tags": ["Strict_Num"]}]}
                if stage == "coverage":
                    assert image is not None and image.name == "good.png"
                    issues = []
                    if "2 号线" in data["propositions"][0]["tgt"]:
                        issues.append({"macro_id": "M1", "related_macro_ids": [],
                                       "kind": "unsupported", "reason": "没有线路含义证据"})
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": issues}
                return super().complete(stage, system, payload, image)

        target = self.root / "unsupported"
        model = UnsupportedNumber()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls[("propositions", "M1")], 2)
        self.assertEqual(model.calls[("propositions", "good.png", "M2")], 1)
        self.assertNotIn("2 号线", (target / "propositions.jsonl").read_text(encoding="utf-8"))
        lessons_path = target / "lessons.json"
        write_json(lessons_path, collect_lessons(samples))
        lessons, _ = load_lessons(lessons_path)
        self.assertEqual(lessons["error_counts"]["propositions"]["unsupported"], 1)
        self.assertIn("证据不足则中性转录", apply_lessons(lessons)["propositions"])
        bundle = freeze(samples, 1, lessons=lessons)
        self.assertEqual(bundle["version"], 10)
        self.assertNotIn("2 号线", str(bundle["examples"]))
        old = target / "old.json"
        for version in (1, 7, 8, 9):
            write_json(old, {**bundle, "version": version})
            with self.assertRaisesRegex(Invalid, "unsupported prompt bundle version"):
                load_bundle(old)

    def test_summary_review_only_rejects_unsupported_extra_information(self):
        class Fabricated(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "metadata":
                    self.calls[("metadata", "good.png", None)] += 1
                    summary = ("该店成立于 1998 年，主打本地菜。" if self.calls[("metadata", "good.png", None)] == 1
                               else "图中是一块标牌，写明 9 点开放，星期日除外。")
                    return {**META, "summary": summary}
                if stage == "summary_review":
                    self.calls[("summary_review", "good.png", None)] += 1
                    summary = payload["input"]["metadata"]["summary"]
                    if "1998" in summary:
                        return {"issues": [{"quote": "该店成立于 1998 年", "reason": "原图没有任何成立年份信息"}]}
                    return {"issues": []}
                return super().complete(stage, system, payload, image)

        target = self.root / "summary_grounding"
        model = Fabricated()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls[("metadata", "good.png", None)], 2)
        self.assertEqual(model.calls[("summary_review", "good.png", None)], 2)
        row = json.loads((target / "metadata.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertNotIn("1998", row["summary"])
        self.assertEqual(collect_lessons(samples)["error_counts"]["metadata"]["summary_grounding"], 1)

    def test_summary_review_quote_must_come_from_the_summary(self):
        class BadQuote(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "summary_review":
                    self.calls[("summary_review", "good.png", None)] += 1
                    if self.calls[("summary_review", "good.png", None)] == 1:
                        return {"issues": [{"quote": "摘要里没有这句话", "reason": "无依据"}]}
                    return {"issues": []}
                return super().complete(stage, system, payload, image)

        target = self.root / "summary_quote"
        model = BadQuote()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls[("summary_review", "good.png", None)], 2)
        self.assertIn("metadata", samples[0].records)
        self.assertEqual(collect_lessons(samples)["error_counts"]["summary_review"]["references"], 1)

    def test_unresolved_summary_blocks_every_downstream_stage(self):
        class AlwaysFabricated(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "summary_review":
                    return {"issues": [{"quote": META["summary"], "reason": "原图没有这些内容"}]}
                return super().complete(stage, system, payload, image)

        s = Sample(self.images / "good.png")
        pipeline = Pipeline(AlwaysFabricated(), PROMPTS, {}, retries=1)
        for stage in STAGES:
            pipeline.apply(stage, s)
        self.assertNotIn("metadata", s.records)
        self.assertNotIn("propositions", s.records)
        failed = next(event for event in s.events if event["status"] == "failed")
        self.assertEqual(failed["code"], "summary_grounding")
        self.assertEqual(s.events[-1]["status"], "blocked")

    def test_summary_style_is_not_reviewed_by_the_program(self):
        class OddStyle(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "metadata":
                    return {**META, "summary": "图中是一块标牌 9 点开放"}
                return super().complete(stage, system, payload, image)

        target = self.root / "summary_style"
        model = OddStyle()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls[("summary_review", "good.png", None)], 1)
        self.assertEqual(samples[0].records["metadata"][0]["summary"], "图中是一块标牌 9 点开放")

    def test_translation_gate_retries_before_publishing(self):
        class ExtraWords(FakeModel):
            def complete(self, stage, system, payload, image):
                key = ("propositions", "good.png", "M1")
                if stage == "propositions" and payload["input"]["macro_block"]["macro_id"] == "M1":
                    self.calls[key] += 1
                    tgt = "对应的译文是：9 点开放。" if self.calls[key] == 1 else "9 点开放。"
                    return {"propositions": [{"src": "Open at 9.", "tgt": tgt, "interp_score": 4, "tags": []}]}
                return super().complete(stage, system, payload, image)

        target = self.root / "translation_gate"
        model = ExtraWords()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls[("propositions", "good.png", "M1")], 3)
        self.assertNotIn("对应的译文是", (target / "propositions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(collect_lessons(samples)["error_counts"]["propositions"]["translation_extra"], 1)

    def test_translation_review_kind_triggers_proposition_repair(self):
        class MissingPunctuation(FakeModel):
            def complete(self, stage, system, payload, image):
                data = payload["input"]
                if stage == "propositions" and data["macro_block"]["macro_id"] == "M1":
                    self.calls[("propositions", "good.png", "M1")] += 1
                    tgt = "9 点开放。" if "coverage_feedback" in payload else "9 点开放"
                    return {"propositions": [{"src": "Open at 9.", "tgt": tgt, "interp_score": 4, "tags": []}]}
                if stage == "coverage":
                    issues = []
                    if data["propositions"][0]["tgt"] == "9 点开放":
                        issues.append({"macro_id": "M1", "related_macro_ids": [],
                                       "kind": "translation", "reason": "译文缺少与原文对应的句末标点"})
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": issues}
                return super().complete(stage, system, payload, image)

        target = self.root / "translation_review"
        model = MissingPunctuation()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls[("propositions", "good.png", "M1")], 2)
        self.assertIn("propositions", samples[0].records)
        self.assertEqual(samples[0].records["propositions"][0]["tgt"], "9 点开放。")
        self.assertEqual(collect_lessons(samples)["error_counts"]["propositions"]["translation"], 1)

    def test_missing_review_blocks_seed_but_retains_lessons(self):
        class IncompleteJudge(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "coverage":
                    return {"reviewed_macro_ids": ["M1"], "issues": []}
                return super().complete(stage, system, payload, image)

        sample = Sample(self.images / "good.png")
        pipeline = Pipeline(IncompleteJudge(), PROMPTS, {}, retries=1)
        for stage in STAGES:
            pipeline.apply(stage, sample)
        self.assertNotIn("propositions", sample.records)
        self.assertNotIn("additional_info", sample.records)
        lessons = collect_lessons([sample])
        self.assertEqual(lessons["error_counts"]["coverage"]["references"], 2)
        self.assertEqual(collect_lessons([], lessons), lessons)
        with self.assertRaisesRegex(Invalid, "no seed passed"):
            freeze([sample], 1, lessons=lessons)

    def test_cli_applies_previous_lessons_and_saves_them_on_no_pass(self):
        from unittest.mock import patch
        from huawei_annotator.__main__ import main

        history = Sample(self.images / "good.png")
        history.note("propositions", "coverage_failed", "unsupported")
        previous = self.root / "previous.json"
        write_json(previous, collect_lessons([history]))

        class RejectAll(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "coverage":
                    return {"reviewed_macro_ids": [], "issues": []}
                return super().complete(stage, system, payload, image)

            def close(self):
                pass

        output = PROJECT / "output" / "tests" / self.root.name / "no_pass"
        argv = ["seed", "--images", str(self.images),
                "--out", str(output), "--lessons", str(previous), "--allow-api", "--workers", "1",
                "--sample-size", "12"]
        with patch(
            "huawei_annotator.__main__.APIClient", return_value=RejectAll(),
        ) as constructor, patch("sys.stderr"), patch("builtins.print"):
            self.assertEqual(main(argv), 1)
        model = constructor.return_value
        prompt = next(system for stage, _, _, system in model.payloads if stage == "propositions")
        self.assertIn("证据不足则中性转录", prompt)
        self.assertFalse((output / "prompt_bundle.json").exists())
        lessons, _ = load_lessons(output / "lessons.json")
        self.assertEqual(lessons["error_counts"]["propositions"]["unsupported"], 1)
        self.assertIn("references", lessons["error_counts"]["coverage"])

    def test_macro_repair_targets_only_bad_block_and_flows_downstream(self):
        class WrongMacro(FakeModel):
            def complete(self, stage, system, payload, image):
                data = payload["input"]
                if stage == "macro_blocks":
                    bad = {**BLOCKS["macro_blocks"][1], "ps": "圆形9是出口编号"}
                    return {"macro_blocks": [BLOCKS["macro_blocks"][0], bad]}
                if stage == "macro_review":
                    assert image is not None
                    block = data["macro_blocks"][1]
                    issues = [] if "出口" not in block["ps"] else [macro_error("M2", "号码作用无证据", field="ps", quote="出口编号")]
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": issues, "transcription_checks": []}
                if stage == "macro_repair":
                    assert image is not None
                    self.calls[stage] += 1
                    assert [row["macro_id"] for row in data["macro_blocks"]] == ["M2"]
                    fixed = {**data["macro_blocks"][0], "ps": "圆形标记显示9"}
                    if self.calls[stage] == 1:
                        return {"macro_blocks": [fixed, {**fixed, "macro_id": "M1"}]}
                    return {"macro_blocks": [fixed]}
                if stage == "propositions" and data["macro_block"]["macro_id"] == "M2":
                    assert data["macro_block"]["ps"] == "圆形标记显示9"
                return super().complete(stage, system, payload, image)

        model = WrongMacro()
        target = self.root / "macro_repair"
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        sample = samples[0]
        self.assertEqual(model.calls["macro_repair"], 2)
        self.assertEqual(sample.data("macro_blocks")[0], {**BLOCKS["macro_blocks"][0], "macro_id": "M1"})
        self.assertEqual(sample.data("macro_blocks")[1]["ps"], "圆形标记显示9")
        self.assertNotIn("出口编号", (target / "macro_blocks.jsonl").read_text(encoding="utf-8"))
        lesson = collect_lessons(samples)
        self.assertEqual(lesson["error_counts"]["macro_blocks"]["macro_grounding"], 1)
        self.assertEqual(lesson["error_counts"]["macro_repair"]["references"], 1)
        bundle = freeze(samples, 1, lessons=lesson)
        self.assertIn("可见事实和推断", bundle["prompts"]["macro_blocks"])
        self.assertNotIn("号码作用无证据", str(bundle))
        self.assertNotIn("圆形9是出口编号", str(bundle))
        self.assertNotIn("号码作用无证据", str(lesson))
        log = target / "macro_diagnostics.jsonl"
        if os.name != "nt":
            self.assertEqual(log.stat().st_mode & 0o777, 0o600)
        entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0], {"sample_id": "good.png", "macro_id": "M2", "review": 1,
                                     "reason": "号码作用无证据", "severity": "error",
                                     "reported_severity": "error", "downgrade": None,
                                     "evidence": {"field": "ps", "quote": "出口编号", "observed": "原图标牌可见对应文字"},
                                     "before": {**BLOCKS["macro_blocks"][1], "ps": "圆形9是出口编号"},
                                     "after": {**BLOCKS["macro_blocks"][1], "ps": "圆形标记显示9"},
                                     "repair": "generated", "recheck": "not_flagged"})
        self.assertEqual(sample.macro_diagnostics, [])

    def test_unresolved_macro_is_not_published_or_used(self):
        class RejectMacros(FakeModel):
            def complete(self, stage, system, payload, image):
                data = payload["input"]
                if stage == "macro_review":
                    self.calls[stage] += 1
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": [macro_error("M2", "仍有误读")], "transcription_checks": []}
                if stage == "macro_repair":
                    return {"macro_blocks": data["macro_blocks"]}
                return super().complete(stage, system, payload, image)

        model = RejectMacros()
        target = self.root / "macro_blocked"
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(model.calls["macro_review"], 2)
        self.assertEqual(validate_output(target), dict(zip(STAGES, [1, 0, 0, 0])))
        self.assertEqual(collect_lessons(samples)["error_counts"]["macro_blocks"]["macro_grounding"], 2)
        log = target / "macro_diagnostics.jsonl"
        first, second = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(first["after"], second["before"])
        self.assertEqual(first["recheck"], "flagged")
        self.assertEqual(second["repair"], "retry_exhausted")
        self.assertIsNone(second["after"])
        self.assertIsNone(second["recheck"])

    def test_macro_review_requires_every_block_once(self):
        blocks = {"M1": {}, "M2": {}}
        for ids in (["M1"], ["M1", "M1"], ["M1", "M9"]):
            with self.subTest(ids=ids), self.assertRaisesRegex(Invalid, "every macro ID exactly once"):
                parse_review({"reviewed_macro_ids": ids, "issues": []}, blocks)

    def test_macro_repair_rejects_duplicate_and_missing_ids(self):
        issue = {"macro_id": "M1", "reason": "校对"}
        blocks = {f"M{i}": {"sample_id": "good.png", "macro_id": f"M{i}", **row}
                  for i, row in enumerate(BLOCKS["macro_blocks"], 1)}
        first = {k: v for k, v in blocks["M1"].items() if k != "sample_id"}
        for rows, issues in [([first, first], [issue]), ([first], [issue, {**issue, "macro_id": "M2"}])]:
            class BadRepair:
                def complete(self, *args):
                    return {"macro_blocks": rows}

            pipeline = Pipeline(BadRepair(), PROMPTS, {}, retries=0)
            with self.assertRaisesRegex(Invalid, "macro ID"):
                pipeline.repair_macros(Sample(self.images / "good.png"), META, blocks, issues)

    def test_macro_diagnostics_distinguish_repair_and_recheck_failures(self):
        for mode in ("repair", "recheck"):
            class FailingMacro(FakeModel):
                def complete(self, stage, system, payload, image):
                    if stage == "macro_review":
                        self.calls[stage] += 1
                        if self.calls[stage] > 1:
                            return {"reviewed_macro_ids": ["M1"], "issues": [], "untrusted": "do not persist"}
                        return {"reviewed_macro_ids": ["M1", "M2"], "issues": [macro_error("M2", "校对")], "transcription_checks": []}
                    if stage == "macro_repair":
                        if mode == "repair":
                            return {"macro_blocks": [], "untrusted": "do not persist"}
                        return {"macro_blocks": payload["input"]["macro_blocks"]}
                    return super().complete(stage, system, payload, image)

            target = self.root / f"diag_failure_{mode}"
            model = FailingMacro()
            run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                workers=1, config={}, progress=lambda _: None)
            text = (target / "macro_diagnostics.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("do not persist", text)
            row = json.loads(text)
            if mode == "repair":
                self.assertEqual(row["repair"], "failed")
                self.assertEqual(row["repair_error"], "fields")
                self.assertIsNone(row["after"])
            else:
                self.assertEqual(row["repair"], "generated")
                self.assertIsNotNone(row["after"])
                self.assertEqual(row["recheck"], "unavailable")
                self.assertEqual(row["recheck_error"], "fields")
            self.assertEqual(validate_output(target)["macro_blocks"], 0)

    def test_macro_advisories_do_not_trigger_repair_or_learning(self):
        class Advisories(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "macro_review":
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": [
                        {"macro_id": "M1", "severity": "hint", "reason": "仅提示，建议换行", "evidence": None},
                        macro_error("M2", "引用了底稿不存在的文字", quote="Fonju"),
                    ], "transcription_checks": []}
                if stage == "macro_repair":
                    raise AssertionError("advisories must not consume a repair request")
                return super().complete(stage, system, payload, image)

        model = Advisories()
        target = self.root / "macro_advisories"
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None)
        self.assertEqual(validate_output(target)["macro_blocks"], 2)
        self.assertNotIn("macro_grounding", collect_lessons(samples)["error_counts"]["macro_blocks"])
        log = target / "macro_diagnostics.jsonl"
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["severity"] for r in rows], ["hint", "uncertain"])
        self.assertEqual(rows[1]["reported_severity"], "error")
        self.assertEqual(rows[1]["downgrade"], "quote_mismatch")
        self.assertTrue(all(r["repair"] == "not_applicable" and r["after"] is None for r in rows))
        self.assertNotIn("仅提示", str(freeze(samples, 1)["examples"]))

    def test_macro_evidence_missing_or_empty_is_not_a_hard_error(self):
        block = {"M2": {"src": "Except Sunday.", "tgt": "星期日除外。", "ps": ""}}
        cases = [(None, "missing_evidence"),
                 ({"field": "src", "quote": "Except Sunday.", "observed": ""}, "missing_evidence"),
                 ({"field": "src", "quote": "", "observed": "原图出现一个明确词组"}, "quote_mismatch"),
                 ({"field": "ps", "quote": "", "observed": "原图可见地址标志但未描述"}, None)]
        for evidence, code in cases:
            issue = {**macro_error("M2", "底稿需要校对"), "evidence": evidence}
            reply = {"reviewed_macro_ids": ["M2"], "issues": [issue]}
            [row] = parse_review(reply, block, macro=True)
            self.assertEqual(row["downgrade"], code)
            self.assertEqual(row["severity"], "uncertain" if code else "error")
        with self.assertRaisesRegex(Invalid, "invalid macro issue severity"):
            parse_review({"reviewed_macro_ids": ["M2"], "issues": [
                {**macro_error("M2", "校对"), "severity": "unknown"},
            ]}, block, macro=True)

    def test_critical_hint_is_reread_before_and_after_repair(self):
        class RemoteControl:
            def __init__(self, unclear=False):
                self.calls = []
                self.unclear = unclear

            def complete(self, stage, system, payload, image):
                self.calls.append(stage)
                data = payload["input"]
                if stage == "metadata":
                    return META
                if stage == "summary_review":
                    return {"issues": []}
                if stage == "macro_blocks":
                    return {"macro_blocks": [{"src": "밝기/색깔", "tgt": "亮度／颜色", "ps": "左侧黑键"},
                                             {"src": "온도", "tgt": "温度", "ps": "右侧按键"}]}
                if stage == "macro_review":
                    checks = [{"macro_id": "M1", "region": "左侧黑色双行按键"}] if data["macro_blocks"][0]["src"] == "밝기/색깔" else []
                    hints = [{"macro_id": "M1", "severity": "hint", "evidence": None,
                              "reason": "建议核对亮度和颜色按键读法"}] if checks else []
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": hints,
                            "transcription_checks": checks}
                if stage == "transcription_review":
                    assert image is not None
                    [target] = data["targets"]
                    assert set(target) == {"macro_id", "region", "src"} and target["macro_id"] == "M1"
                    assert "建议核对" not in str(payload)
                    quote = target["src"]
                    return {"readings": [{"macro_id": "M1", "quote": quote,
                                          "reading": "" if self.unclear else "바람 세기", "reason": "黑键两行白字"}]}
                if stage == "macro_repair":
                    [block] = data["macro_blocks"]
                    assert block["macro_id"] == "M1"
                    assert data["issues"][0]["evidence"]["observed"] == "바람 세기"
                    return {"macro_blocks": [{**block, "src": "바람 세기", "tgt": "风量"}]}
                if stage == "propositions":
                    block = data["macro_block"]
                    assert block["src"] in {"바람 세기", "온도"}
                    return {"propositions": [{"src": block["src"], "tgt": block["tgt"], "interp_score": 4, "tags": []}]}
                if stage == "coverage":
                    return {"reviewed_macro_ids": ["M1", "M2"], "issues": []}
                if stage == "additional_info":
                    return {"additional_info": []}
                raise AssertionError(stage)

        from huawei_annotator.model import RequestBudget

        for name in ("verified", "unclear", "budget"):
            model = RemoteControl(unclear=name == "unclear")
            backend = RequestBudget(model, 3) if name == "budget" else model
            target = self.root / f"risk_{name}"
            samples = run([self.images / "good.png"], target, Pipeline(backend, PROMPTS, {}, retries=1),
                          workers=1, config={}, progress=lambda _: None)
            statuses = [json.loads(line) for line in (target / "macro_diagnostics.jsonl").read_text(encoding="utf-8").splitlines()]
            if name == "verified":
                self.assertEqual(model.calls.count("transcription_review"), 2)
                self.assertEqual(model.calls.count("macro_repair"), 1)
                self.assertEqual([r["transcription_status"] for r in statuses], ["different", "match"])
                self.assertEqual(statuses[0]["recheck"], "not_flagged")
                self.assertEqual(validate_output(target)["propositions"], 2)
                self.assertNotIn("亮度", (target / "propositions.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(collect_lessons(samples)["error_counts"]["macro_blocks"], {"transcription_grounding": 1})
            else:
                self.assertNotIn("macro_repair", model.calls)
                self.assertNotIn("propositions", model.calls)
                self.assertEqual(validate_output(target)["macro_blocks"], 0)
                code = "budget" if name == "budget" else "transcription_unresolved"
                self.assertEqual(next(e for e in samples[0].events if e["status"] == "failed")["code"], code)
                if name == "unclear":
                    self.assertEqual(statuses[0]["transcription_status"], "unclear")

    def test_transcription_checks_require_exact_quotes_and_all_targets(self):
        blocks = {"M1": {"src": "온도"}, "M2": {"src": "기능"}}
        row = {"macro_id": "M1", "quote": "온도", "reading": "온도", "reason": "原图可读"}
        with self.assertRaisesRegex(Invalid, "every requested macro"):
            parse_transcription_review({"readings": [row]}, {"M1": "left", "M2": "right"}, blocks)
        row.update(quote="기능", reading="기능")
        with self.assertRaisesRegex(Invalid, "quote does not match"):
            parse_transcription_review({"readings": [row]}, {"M1": "left"}, blocks)


    def test_transcription_status_is_derived_from_reading(self):
        targets = {"M1": "左侧按钮"}
        block = {"M1": {"src": "바람\n세기"}}
        row = {"macro_id": "M1", "quote": "바람\n세기", "reading": "바람  세기", "reason": "可见两行"}
        self.assertEqual(parse_transcription_review({"readings": [row]}, targets, block)["M1"]["status"], "match")
        for reading, expected in [("", "unclear"), ("밝기", "different")]:
            response = {"readings": [{**row, "reading": reading}]}
            self.assertEqual(parse_transcription_review(response, targets, block)["M1"]["status"], expected)
        with self.assertRaisesRegex(Invalid, "quote does not match"):
            parse_transcription_review({"readings": [{**row, "quote": ""}]}, targets, block)
        new = {**row, "quote": ""}
        self.assertEqual(parse_transcription_review({"readings": [new]}, targets, {"M1": {"src": ""}})["M1"]["status"], "different")
        with self.assertRaisesRegex(Invalid, "fields"):
            parse_transcription_review({"readings": [{**row, "status": "different"}]}, targets, block)
    def test_completed_run_resumes_without_new_model_calls(self):
        target = self.root / "resume_complete"
        first = FakeModel()
        run([self.images / "good.png"], target, Pipeline(first, PROMPTS, {}, retries=1),
            workers=2, config={}, progress=lambda _: None)
        second = FakeModel()
        samples = run([self.images / "good.png"], target, Pipeline(second, PROMPTS, {}, retries=1),
                      workers=2, config={}, progress=lambda _: None, resume=True)
        self.assertEqual(second.calls, {})
        self.assertEqual(validate_output(target), dict(zip(STAGES, [1, 2, 2, 1])))
        prop = json.loads((target / "propositions.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertNotIn("summary_required", prop)
        self.assertIn(prop["interp_score"], range(1, 6))
        meta = json.loads((target / "metadata.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(meta["summary"], META["summary"])
        with self.assertRaisesRegex(Invalid, "configuration changed"):
            run([self.images / "good.png"], target, Pipeline(second, PROMPTS, {}, retries=1),
                workers=1, config={"changed": True}, progress=lambda _: None, resume=True)

    def test_partial_run_repairs_failed_stage_without_repeating_metadata(self):
        class StopAtMacros(FakeModel):
            def complete(self, stage, system, payload, image):
                if stage == "metadata":
                    return META
                if stage == "macro_blocks":
                    raise Invalid("transient_api", "offline interruption")
                return super().complete(stage, system, payload, image)

        target = self.root / "resume_partial"
        run([self.images / "good.png"], target, Pipeline(StopAtMacros(), PROMPTS, {}, retries=0),
            workers=1, config={}, progress=lambda _: None)
        self.assertEqual(validate_output(target), dict(zip(STAGES, [1, 0, 0, 0])))
        model = FakeModel()
        samples = run([self.images / "good.png"], target, Pipeline(model, PROMPTS, {}, retries=1),
                      workers=1, config={}, progress=lambda _: None, resume=True)
        self.assertNotIn(("metadata", "good.png", None), model.calls)
        self.assertEqual(model.calls[("macro_blocks", "good.png", None)], 1)
        self.assertEqual(validate_output(target), dict(zip(STAGES, [1, 2, 2, 1])))
