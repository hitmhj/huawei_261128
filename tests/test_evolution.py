from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from huawei_annotator.__main__ import PROJECT, validate_output
from huawei_annotator.bundle import load_bundle
from huawei_annotator.evolution import EvolutionConfig, evolve, sample_batches
from huawei_annotator.schema import Invalid


class ToyModel:
    def __init__(self, failures=None):
        self.failures = failures or {}
        self.calls = []
        self.review_count = Counter()

    def complete(self, stage, system, payload, image):
        name = image.name if image else None
        self.calls.append((stage, name, system, payload))
        data = payload["input"]
        if stage == "metadata":
            return {"lang": {"src": ["en"], "tgt": "zh"}, "domain": "Scene/Sign_Notice",
                    "summary": "图中是一块指示牌，标出 7 号出口。"}
        if stage == "summary_review":
            return {"issues": []}
        if stage == "macro_blocks":
            return {"macro_blocks": [{"src": "Exit 7", "tgt": "7 号出口", "ps": ""}]}
        if stage == "macro_review":
            self.review_count[name] += 1
            issues = [{"macro_id": "M1", "reason": "需要中性描述", "severity": "error", "evidence": {"field": "src", "quote": "Exit 7", "observed": "原图仅有数字7"}}] if self.review_count[name] <= self.failures.get(name, 0) else []
            return {"reviewed_macro_ids": ["M1"], "issues": issues, "transcription_checks": []}
        if stage == "macro_repair":
            return {"macro_blocks": data["macro_blocks"]}
        if stage == "propositions":
            return {"propositions": [{"src": "Exit 7", "tgt": "7 号出口", "interp_score": 4, "tags": ["Strict_Num"]}]}
        if stage == "coverage":
            return {"reviewed_macro_ids": ["M1"], "issues": []}
        if stage == "additional_info":
            return {"additional_info": []}
        raise AssertionError(stage)

    def close(self):
        pass


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class EvolutionTests(unittest.TestCase):
    def test_unlimited_budgets_still_count_requests(self):
        code, out, report = self.execute("unlimited", ToyModel(),
                                         settings=replace(self.config, evolution_requests=None, production_requests=None))
        self.assertEqual(code, 0)
        self.assertEqual(report["requests"]["evolution"], {"limit": None, "used": 28})
        self.assertEqual(report["requests"]["production"], {"limit": None, "used": 35})
        self.assertEqual(report["status"], "production_complete")

    def test_exact_evolution_limit_can_promote_a_completed_round(self):
        code, out, report = self.execute("exact_limit", ToyModel(),
                                         settings=replace(self.config, evolution_requests=28))
        self.assertEqual(code, 0)
        self.assertEqual(report["stop_reason"], "quality_threshold")

    def test_budget_failure_can_resume_with_unlimited_budget(self):
        target = self.root / "resume_unlimited"
        limited = replace(self.config, evolution_requests=13)
        first = evolve(self.paths, target, ToyModel(), limited,
                       config={"max_requests": 13, "production_max_requests": 80},
                       progress=lambda _: None, generate_html=False)
        self.assertEqual(first, 1)
        unlimited = replace(self.config, evolution_requests=None, production_requests=None)
        second = evolve(self.paths, target, ToyModel(), unlimited,
                        config={"max_requests": None, "production_max_requests": None},
                        progress=lambda _: None, resume=True, generate_html=False)
        self.assertEqual(second, 0)
        report = read_json(target / "evolution.json")
        self.assertEqual(report["status"], "production_complete")
        self.assertEqual(report["requests"]["evolution"], {"limit": None, "used": 15})

    def test_skip_html_applies_to_every_round_and_production(self):
        target = self.root / "without_html"
        code = evolve(self.paths, target, ToyModel(), self.config, config={},
                      progress=lambda _: None, generate_html=False)
        self.assertEqual(code, 0)
        self.assertEqual(list(target.rglob("viewer.html")), [])
        self.assertTrue((target / "production/propositions.jsonl").is_file())

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix=".offline-evolve-", dir=Path(__file__).resolve().parent))
        cls.images = cls.root / "images"
        cls.images.mkdir()
        cls.paths = [cls.images / f"{i}.png" for i in range(7)]
        for path in cls.paths:
            path.write_bytes(b"mock image")
        cls.config = EvolutionConfig(batch_size=2, max_rounds=3, seed=11, few_shot=3,
                                     min_pass_rate=1.0, evolution_requests=80,
                                     production_requests=80, workers=1, retries=0)

    def execute(self, name, model, *, settings=None, paths=None):
        target = self.root / name
        code = evolve(self.paths if paths is None else paths, target, model, settings or self.config,
                      config={}, progress=lambda _: None)
        return code, target, read_json(target / "evolution.json")

    def test_sampling_is_repeatable_without_replacement_and_skips_tail(self):
        first = list(sample_batches(self.paths, 2, 4, 11))
        second = list(sample_batches(self.paths, 2, 4, 11))
        self.assertEqual(first, second)
        self.assertEqual([len(batch) for batch in first], [2, 2, 2])
        self.assertEqual(len({path for batch in first for path in batch}), 6)

    def test_evolve_freeze_and_produce_includes_all_sampled_images(self):
        batches = list(sample_batches(self.paths, 2, 3, 11))
        bad = batches[1][0].name
        model = ToyModel({bad: 1})
        code, out, report = self.execute("success", model)
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "production_complete")
        self.assertEqual([r["pass_rate"] for r in report["rounds"]], [1.0, 0.5, 1.0])
        self.assertEqual([r["qualified"] for r in report["rounds"]], [False, False, True])
        self.assertEqual(report["frozen"]["round"], 3)
        self.assertEqual((out / "prompt_bundle.json").read_bytes(),
                         (out / "round_03" / "input_prompt_bundle.json").read_bytes())
        self.assertEqual(report["frozen"]["sha256"], sha256((out / "prompt_bundle.json").read_bytes()).hexdigest())
        bundle, _ = load_bundle(out / "prompt_bundle.json")
        self.assertIn("可见事实和推断", bundle["prompts"]["macro_blocks"])
        self.assertEqual(bundle["error_counts"]["macro_blocks"]["macro_grounding"], 1)
        manifest = read_json(out / "production" / "manifest.json")
        self.assertEqual(manifest["sample_ids"], [path.name for path in self.paths])
        self.assertEqual(manifest["config"]["reused_sample_ids"], sorted(path.name for path in batches[2]))
        self.assertEqual(validate_output(out / "production"), {"metadata": 7, "macro_blocks": 7,
                                                               "propositions": 7, "additional_info": 0})
        self.assertEqual(report["requests"]["production"]["used"], 5 * 7)
        self.assertEqual(report["production"]["reused"], 2)
        self.assertEqual(model.review_count[bad], 2)

    def test_passing_round_does_not_rewrite_the_frozen_prompt(self):
        batches = list(sample_batches(self.paths, 2, 3, 11))
        model = ToyModel({batches[1][0].name: 1})
        code, out, report = self.execute("pass_with_repair", model, settings=replace(self.config, retries=1))
        self.assertEqual(code, 0)
        self.assertEqual(report["frozen"]["round"], 2)
        self.assertEqual(len(report["rounds"]), 2)
        bundle, _ = load_bundle(out / "prompt_bundle.json")
        self.assertEqual(bundle["error_counts"]["macro_blocks"], {})
        self.assertEqual(read_json(out / "lessons.json")["error_counts"]["macro_blocks"], {"macro_grounding": 1})
        self.assertFalse((out / "round_03").exists())

    def test_evolution_budget_never_leaks_into_production(self):
        model = ToyModel()
        code, out, report = self.execute("evolution_budget", model,
                                         settings=replace(self.config, evolution_requests=13))
        self.assertEqual(code, 1)
        self.assertEqual(report["stop_reason"], "evolution_budget")
        self.assertEqual(len(model.calls), 13)
        self.assertEqual(report["requests"]["production"]["used"], 0)
        self.assertFalse((out / "prompt_bundle.json").exists())
        self.assertFalse((out / "production").exists())

    def test_production_budget_preserves_reused_rows_without_new_rounds(self):
        model = ToyModel()
        code, out, report = self.execute("production_budget", model,
                                         settings=replace(self.config, production_requests=3))
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "production_partial")
        self.assertEqual(report["production"]["stop_reason"], "production_budget")
        self.assertEqual(report["production"]["completed"], 2)
        self.assertEqual(report["requests"]["production"]["used"], 3)
        self.assertEqual(len(report["rounds"]), 2)
        self.assertEqual(validate_output(out / "production")["propositions"], 2)

    def test_insufficient_or_unqualified_batches_do_not_produce(self):
        model = ToyModel()
        with self.assertRaisesRegex(Invalid, "two complete mini-batches"):
            self.execute("insufficient", model, paths=self.paths[:3])
        self.assertEqual(model.calls, [])
        for label, max_rounds, count, reason in [("rounds", 2, 7, "round_limit"),
                                                 ("samples", 3, 5, "sample_exhausted")]:
            paths = self.paths[:count]
            batch = list(sample_batches(paths, 2, max_rounds, 11))[1]
            model = ToyModel({path.name: 20 for path in batch})
            code, out, report = self.execute(label, model, paths=paths,
                                             settings=replace(self.config, max_rounds=max_rounds))
            self.assertEqual(code, 1)
            self.assertEqual(report["stop_reason"], reason)
            self.assertFalse((out / "production").exists())

    def test_evolve_resumes_completed_production_without_new_requests(self):
        model = ToyModel()
        target = self.root / "resume_complete"
        settings = replace(self.config, max_rounds=2)
        first = evolve(self.paths, target, model, settings, config={}, progress=lambda _: None)
        self.assertEqual(first, 0)
        resumed_model = ToyModel()
        second = evolve(self.paths, target, resumed_model, settings,
                        config={}, progress=lambda _: None, resume=True)
        self.assertEqual(second, 0)
        self.assertEqual(resumed_model.calls, [])
        self.assertEqual(validate_output(target / "production"), {"metadata": 7, "macro_blocks": 7,
                                                                   "propositions": 7, "additional_info": 0})

    def test_cli_wires_both_explicit_budgets_to_the_complete_cycle(self):
        from unittest.mock import patch
        from huawei_annotator.__main__ import main

        model = ToyModel()
        out = PROJECT / "output" / "tests" / self.root.name / "cli"
        args = ["evolve", "--allow-api", "--images", str(self.images),
                "--out", str(out), "--production-max-requests", "40", "--max-requests", "40", "--workers", "1"]
        with patch(
            "huawei_annotator.__main__.APIClient", return_value=model,
        ), patch("sys.stderr"), patch("builtins.print"):
            self.assertEqual(main(args), 0)
        report = read_json(out / "evolution.json")
        self.assertEqual(report["requests"]["evolution"], {"limit": 40, "used": 28})
        self.assertEqual(report["requests"]["production"], {"limit": 40, "used": 35})
        self.assertEqual(report["production"]["completed"], 7)
