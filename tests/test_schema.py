from collections import Counter
import unittest

from huawei_annotator.schema import DOMAINS, Invalid, parse_json, validate_links, validate_row

SID = "example.png"
META = {"sample_id": SID, "lang": {"src": ["fr", "zh-Hant"], "tgt": "zh"},
        "domain": "Chart/Bar_Line"}
MACRO = {"sample_id": SID, "macro_id": "M1", "src": "", "tgt": "", "ps": "两条曲线相交。"}
PROP = {"sample_id": SID, "macro_id": "M1", "pros_id": "P1", "src": "Two curves cross.",
        "tgt": "两条曲线相交。", "tags": ["Core"]}
ADD = {"sample_id": SID, "macro_id": "M1", "pros_id": None, "add_id": "A1", "output": "图外术语定义。"}


def tables():
    return {"metadata": [META], "macro_blocks": [MACRO], "propositions": [PROP], "additional_info": [ADD]}


class SchemaTests(unittest.TestCase):
    def test_taxonomy(self):
        self.assertEqual(Counter(s.split("/")[0] for s in DOMAINS),
                         {"Scene": 3, "Document": 3, "Table": 3, "Chart": 3, "Infographic": 2, "Academic": 2})

    def test_strict_json(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '```{} ```', '[]\n{}', r'"\uD800"'):
            with self.subTest(text=text), self.assertRaises(Invalid):
                parse_json(text)
        self.assertEqual(parse_json('{"x":"中文"}'), {"x": "中文"})

    def test_lang_and_tags(self):
        for tags in (["Core", "Detail"], ["Detail", "Detail"], ["Core", "wrong"], ["Strict_Num"], ["Core", {}]):
            with self.assertRaisesRegex(Invalid, "exactly one weight"):
                validate_row("propositions", {**PROP, "tags": tags})
        for src in (["EN", "en"], ["und", "fr"], [], ["English"]):
            with self.assertRaises(Invalid):
                validate_row("metadata", {**META, "lang": {"src": src, "tgt": "zh"}})

    def test_duplicate_and_orphan_keys(self):
        for stage, duplicate in [("metadata", META), ("macro_blocks", MACRO),
                                 ("propositions", PROP), ("additional_info", ADD)]:
            records = tables()
            records[stage].append(duplicate)
            with self.subTest(stage=stage), self.assertRaisesRegex(Invalid, "duplicate"):
                validate_links(records)
        records = tables()
        records["propositions"] = [{**PROP, "macro_id": "M2"}]
        with self.assertRaisesRegex(Invalid, "missing macro"):
            validate_links(records)

    def test_additional_anchors(self):
        for pid in (None, "", "P1"):
            records = tables()
            records["additional_info"] = [{**ADD, "pros_id": pid}]
            validate_links(records)
        records["additional_info"] = [{**ADD, "pros_id": "P2"}]
        with self.assertRaisesRegex(Invalid, "missing proposition"):
            validate_links(records)

    def test_file_id_path_guard_and_visual_only_macro(self):
        validate_row("macro_blocks", MACRO)
        for name in ("../example.png", "/example.png", "folder/example.png", "C:\example.png", "x.txt"):
            with self.assertRaisesRegex(Invalid, "sample_id"):
                validate_row("metadata", {**META, "sample_id": name})
        with self.assertRaisesRegex(Invalid, "paired src/tgt"):
            validate_row("macro_blocks", {**MACRO, "src": "source only"})
