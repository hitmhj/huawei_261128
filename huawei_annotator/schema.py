"""Strict JSON and dataset schema, independent of the model SDK."""
import json
import re
from pathlib import PurePosixPath

DOMAINS = {
    "Scene/Sign_Notice": "路牌、标语、公告",
    "Scene/Menu_Retail": "菜单、包装、零售海报",
    "Scene/UI_Screenshot": "界面截图、社交贴、弹窗",
    "Document/Manual_Guide": "说明书、指南、注意事项",
    "Document/News_Article": "报刊、杂志、多栏长文",
    "Document/Legal_Official": "合同、证件、公文",
    "Table/Financial_Report": "财报、预算、汇率税率表",
    "Table/Spec_Compare": "参数对比、课程时刻表",
    "Table/Receipt_Form": "发票、小票、单据表单",
    "Chart/Bar_Line": "柱状、折线、面积图",
    "Chart/Pie_Proportion": "饼图、环形、堆叠占比图",
    "Chart/Complex_Plot": "散点、热力、雷达、双轴混合图",
    "Infographic/Flow_Arch": "流程图、架构图、时间轴",
    "Infographic/Poster_Summary": "科普长图、商业信息图、混排海报",
    "Academic/Formula_Theorem": "含公式或定理的论文教材截图",
    "Academic/STEM_Diagram": "电路、生物医学、化学结构、地图",
}
WEIGHTS = {"Core", "Detail"}
STRICT = {"Strict_Num", "Strict_Unit", "Strict_Neg_Logic", "Strict_Entity"}
STAGES = ("metadata", "macro_blocks", "propositions", "additional_info")
MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".gif": "image/gif", ".webp": "image/webp"}
FIELDS = {
    "metadata": {"sample_id", "lang", "domain"},
    "macro_blocks": {"sample_id", "macro_id", "src", "tgt", "ps"},
    "propositions": {"sample_id", "macro_id", "pros_id", "src", "tgt", "tags"},
    "additional_info": {"sample_id", "macro_id", "pros_id", "add_id", "output"},
}
LANGUAGE = re.compile(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*")


class Invalid(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def require(condition, code, detail):
    if not condition:
        raise Invalid(code, detail)


def parse_json(text):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "json", "duplicate object key")
            result[key] = value
        return result

    def reject_constant(_):
        raise Invalid("json", "non-finite JSON literal")

    try:
        data = json.loads(text, object_pairs_hook=object_pairs, parse_constant=reject_constant)
        json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return data
    except Invalid:
        raise
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise Invalid("json", "expected one strict UTF-8 JSON value") from exc


def keys(value, expected):
    require(isinstance(value, dict) and value.keys() == expected, "fields",
            f"expected exactly these fields: {', '.join(sorted(expected))}")


def rows(value, field, *, nonempty=False):
    keys(value, {field})
    result = value[field]
    require(isinstance(result, list) and (bool(result) or not nonempty), "fields",
            f"{field} must be a {'nonempty ' if nonempty else ''}array")
    return result


def string(value, field, *, empty=False):
    require(isinstance(value, str) and (bool(value.strip()) or (empty and value == "")),
            "fields", f"invalid string: {field}")


def identifier(value, field, prefix):
    require(isinstance(value, str) and re.fullmatch(fr"{prefix}[1-9][0-9]*", value),
            "ids", f"{field} must be {prefix} followed by a positive integer")


def sample_id(value):
    require(isinstance(value, str) and value not in {"", ".", ".."}
            and not any(ord(c) < 32 or c in "/\\" for c in value)
            and PurePosixPath(value).suffix.lower() in MEDIA,
            "ids", "sample_id must be a supported image filename at the dataset root")


def validate_row(stage, row):
    keys(row, FIELDS[stage])
    sample_id(row["sample_id"])
    if stage == "metadata":
        require(isinstance(row["domain"], str) and row["domain"] in DOMAINS,
                "domain", "domain must belong to the 16-class taxonomy")
        lang = row["lang"]
        keys(lang, {"src", "tgt"})
        src = lang["src"]
        require(lang["tgt"] == "zh" and isinstance(src, list) and src
                and all(isinstance(code, str) and LANGUAGE.fullmatch(code) for code in src)
                and len({code.lower() for code in src}) == len(src),
                "lang", "use unique source language codes and tgt=zh")
        require(not any(code.lower() == "und" for code in src) or len(src) == 1,
                "lang", "und must be used alone")
        return
    identifier(row["macro_id"], "macro_id", "M")
    if stage == "macro_blocks":
        for field in ("src", "tgt", "ps"):
            string(row[field], field, empty=True)
        require(bool(row["src"]) == bool(row["tgt"]) and (row["src"] or row["ps"]),
                "fields", "provide paired src/tgt, or ps for a textless block")
    elif stage == "propositions":
        identifier(row["pros_id"], "pros_id", "P")
        for field in ("src", "tgt"):
            string(row[field], field)
        tags = row["tags"]
        require(isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)
                and len(set(tags)) == len(tags) and len(set(tags) & WEIGHTS) == 1
                and set(tags) <= WEIGHTS | STRICT,
                "tags", "provide exactly one weight and zero or more distinct red-line tags")
    else:
        identifier(row["add_id"], "add_id", "A")
        if row["pros_id"] not in (None, ""):
            identifier(row["pros_id"], "pros_id", "P")
        string(row["output"], "output")


def validate_links(tables):
    """Validate published rows, even when some samples did not pass all gates."""
    meta, macros, props, adds = set(), set(), {}, set()
    prop_macros, prop_samples = set(), set()
    for stage in STAGES:
        for row in tables[stage]:
            validate_row(stage, row)
            sid = row["sample_id"]
            if stage == "metadata":
                require(sid not in meta, "ids", "duplicate sample_id")
                meta.add(sid)
                continue
            parent = (sid, row["macro_id"])
            require(sid in meta, "references", "missing metadata for a child row")
            if stage == "macro_blocks":
                require(parent not in macros, "ids", "duplicate macro_id within a sample")
                macros.add(parent)
                continue
            require(parent in macros, "references", "missing macro for a child row")
            if stage == "propositions":
                key = (sid, row["pros_id"])
                require(key not in props, "ids", "duplicate pros_id within a sample")
                props[key] = row["macro_id"]
                prop_macros.add(parent)
                prop_samples.add(sid)
                continue
            add_key = (sid, row["add_id"])
            require(add_key not in adds, "ids", "duplicate add_id within a sample")
            adds.add(add_key)
            require(sid in prop_samples, "references", "additional_info needs accepted propositions")
            if row["pros_id"] not in (None, ""):
                require(props.get((sid, row["pros_id"])) == row["macro_id"],
                        "references", "extra info refers to a missing proposition or the wrong macro")
    for parent in macros:
        if parent[0] in prop_samples:
            require(parent in prop_macros, "references", "published propositions omit an entire macro")
