from collections import Counter
import unittest

from huawei_annotator.schema import DOMAINS, Invalid, parse_json, validate_links, validate_proposition_source, validate_row

SID = "example.png"
META = {"sample_id": SID, "lang": {"src": ["fr", "zh-Hant"], "tgt": "zh"},
        "domain": "Chart/Bar_Line", "summary": "图中是一张柱状图，比较两个季度的数值。"}
MACRO = {"sample_id": SID, "macro_id": "M1", "src": "", "tgt": "", "ps": "两条曲线相交。"}
PROP = {"sample_id": SID, "macro_id": "M1", "pros_id": "P1", "src": "",
        "tgt": "两条曲线相交。", "interp_score": 4, "tags": []}
ADD = {"sample_id": SID, "macro_id": "M1", "pros_id": None, "add_id": "A1", "output": "图外术语定义。"}


def tables():
    return {"metadata": [META], "macro_blocks": [MACRO], "propositions": [PROP], "additional_info": [ADD]}


class SchemaTests(unittest.TestCase):
    def test_visual_fact_keeps_src_empty(self):
        validate_links(tables())
        records = tables()
        records["propositions"] = [{**PROP, "src": "Two curves cross."}]
        with self.assertRaisesRegex(Invalid, "textless macro"):
            validate_links(records)

    def test_text_proposition_keeps_original_language_and_real_english(self):
        block = {**MACRO, "src": "메뉴\nSamsung", "tgt": "菜单／三星", "ps": ""}
        for source in ("메뉴", "Samsung"):
            validate_proposition_source({**PROP, "src": source}, block)
        for source in ("A menu is visible.", "Menu", "一个菜单"):
            with self.assertRaises(Invalid):
                validate_proposition_source({**PROP, "src": source}, block)
        with self.assertRaisesRegex(Invalid, "parent macro's ps"):
            validate_proposition_source(PROP, block)

    def test_cross_block_sources_use_original_excerpts(self):
        block = {**MACRO, "src": "Open at 9.", "tgt": "9 点开放。"}
        related = {**MACRO, "src": "Except Sunday.", "tgt": "星期日除外。"}
        validate_proposition_source({**PROP, "src": "Open at 9.\nExcept Sunday."}, block, [related])
        with self.assertRaises(Invalid):
            validate_proposition_source({**PROP, "src": "Open at 9 except Sunday."}, block, [related])
        with self.assertRaises(Invalid):
            validate_proposition_source({**PROP, "src": "Except Sunday."}, block, [related])

    def test_taxonomy(self):
        self.assertEqual(Counter(s.split("/")[0] for s in DOMAINS),
                         {"Scene": 3, "Document": 3, "Table": 3, "Chart": 3, "Infographic": 2, "Academic": 2})

    def test_strict_json(self):
        for text in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '```{} ```', '[]\n{}', r'"\uD800"'):
            with self.subTest(text=text), self.assertRaises(Invalid):
                parse_json(text)
        self.assertEqual(parse_json('{"x":"中文"}'), {"x": "中文"})

    def test_scoring_and_tags(self):
        validate_row("propositions", PROP)
        for tags in (["Core"], ["Detail"], ["Strict_Num", "Strict_Num"], ["wrong"], [{}]):
            with self.subTest(tags=tags), self.assertRaisesRegex(Invalid, "red-line"):
                validate_row("propositions", {**PROP, "tags": tags})
        with self.assertRaisesRegex(Invalid, "fields"):
            validate_row("propositions", {**PROP, "summary_required": True})
        for value in (True, 0, 6, 4.0, "4"):
            with self.subTest(interp_score=value), self.assertRaisesRegex(Invalid, "interp_score"):
                validate_row("propositions", {**PROP, "interp_score": value})
        for src in (["EN", "en"], ["und", "fr"], [], ["English"]):
            with self.assertRaises(Invalid):
                validate_row("metadata", {**META, "lang": {"src": src, "tgt": "zh"}})

    def test_summary_must_be_one_unlabeled_paragraph(self):
        validate_row("metadata", META)
        for value in ("", "   ", "第一行\n第二行", "摘要：图中是一张柱状图。", "总结 图中是一张柱状图。", 7):
            with self.subTest(summary=value), self.assertRaises(Invalid):
                validate_row("metadata", {**META, "summary": value})

    def test_translation_must_stay_bare_and_keep_punctuation(self):
        macro = {"sample_id": SID, "macro_id": "M1", "src": "I have a apple.", "tgt": "我有一个苹果。", "ps": ""}
        validate_row("macro_blocks", macro)
        validate_row("macro_blocks", {**macro, "src": "Open 9-18", "tgt": "营业时间 9-18"})
        validate_row("macro_blocks", {**macro, "src": "Chinese", "tgt": "中文"})
        for tgt in ("对应的译文是：我有一个苹果。", "译文：我有一个苹果。", "译文是我有一个苹果。",
                    "翻译为：我有一个苹果。", "Translation: 我有一个苹果。"):
            with self.subTest(tgt=tgt), self.assertRaisesRegex(Invalid, "only the translation"):
                validate_row("macro_blocks", {**macro, "tgt": tgt})
        for src, tgt in (("Open 9-18", "营业时间 9-18。"), ("Open 9-18", "营业时间 9-18！"), ("7", "数字 7；")):
            with self.subTest(tgt=tgt), self.assertRaisesRegex(Invalid, "sentence-final punctuation"):
                validate_row("macro_blocks", {**macro, "src": src, "tgt": tgt})
        prop = {**PROP, "src": "Open 9-18", "tgt": "营业时间 9-18"}
        validate_row("propositions", prop)
        with self.assertRaisesRegex(Invalid, "sentence-final punctuation"):
            validate_row("propositions", {**prop, "tgt": "营业时间 9-18。"})
        with self.assertRaisesRegex(Invalid, "only the translation"):
            validate_row("propositions", {**prop, "tgt": "译文：营业时间 9-18"})
        validate_row("propositions", PROP)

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
        validate_row("metadata", {**META, "sample_id": "scene/menu/example.png"})
        for name in ("../example.png", "/example.png", "./folder/example.png",
                     "folder//example.png", "C:\\example.png", "x.txt"):
            with self.assertRaisesRegex(Invalid, "sample_id"):
                validate_row("metadata", {**META, "sample_id": name})
        with self.assertRaisesRegex(Invalid, "paired src/tgt"):
            validate_row("macro_blocks", {**MACRO, "src": "source only"})
