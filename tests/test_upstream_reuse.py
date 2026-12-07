from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from huawei_annotator.__main__ import load_upstream, validate_output, PROJECT
from huawei_annotator.pipeline import Pipeline, run
from huawei_annotator.prompts import PROMPTS
from test_evolution import ToyModel


class UpstreamReuseTests(unittest.TestCase):
    def setUp(self):
        parent = PROJECT / "output/tests"
        parent.mkdir(parents=True, exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix=".offline-upstream-", dir=parent))
        self.images = self.root / "images"
        self.images.mkdir()
        self.paths = []
        for index in range(4):
            path = self.images / f"{index}.png"
            path.write_bytes(b"offline upstream image")
            self.paths.append(path)

    def execute(self, name, config, *, upstream=None):
        model = ToyModel()
        output = self.root / name
        run(self.paths, output, Pipeline(model, PROMPTS, {}, retries=0), workers=1,
            config=config, image_root=self.images, progress=lambda _: None,
            generate_html=False, upstream_reuse=upstream)
        return output, model

    def test_inherits_only_metadata_and_macros_then_runs_propositions(self):
        source, _ = self.execute("source", {"mode": "source"})
        before = {path.name: path.read_bytes() for path in source.rglob("*.jsonl")}
        upstream = load_upstream(source)
        self.assertEqual(set(upstream), {path.name for path in self.paths})
        target, model = self.execute("target", {"mode": "target"}, upstream=upstream)
        calls = Counter(stage for stage, *_ in model.calls)
        self.assertEqual(calls["metadata"], 0)
        self.assertEqual(calls["macro_blocks"], 0)
        self.assertEqual(calls["macro_review"], 0)
        self.assertEqual(calls["propositions"], 4)
        self.assertEqual(validate_output(target),
                         {"metadata": 4, "macro_blocks": 4, "propositions": 4, "additional_info": 0})
        self.assertEqual(before, {path.name: path.read_bytes() for path in source.rglob("*.jsonl")})
        for stage in ("metadata", "macro_blocks"):
            source_rows = [json.loads(line) for line in (source / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines()]
            target_rows = [json.loads(line) for line in (target / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(source_rows, target_rows)

    def test_requires_both_accepted_upstream_stages(self):
        source, _ = self.execute("partial", {"mode": "source"})
        checkpoint = next((source / "checkpoints/macro_blocks").glob("*.json"))
        data = json.loads(checkpoint.read_text(encoding="utf-8"))
        data["status"] = "failed"
        checkpoint.write_text(json.dumps(data), encoding="utf-8")
        upstream = load_upstream(source)
        self.assertEqual(len(upstream), 3)


if __name__ == "__main__":
    unittest.main()
