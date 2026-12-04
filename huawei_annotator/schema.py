"""Strict JSON and dataset schema, independent of the model SDK."""
import json
import re
import unicodedata
from pathlib import PurePosixPath

from .config import load_control

DOMAINS = load_control("taxonomy")["domains"]
SCORING = load_control("scoring")
STRICT = set(SCORING["red_line_tags"])
STAGES = ("metadata", "macro_blocks", "propositions", "additional_info")
MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".gif": "image/gif", ".webp": "image/webp"}
FIELDS = {
    "metadata": {"sample_id", "lang", "domain", "summary"},
    "macro_blocks": {"sample_id", "macro_id", "src", "tgt", "ps"},
    "propositions": {"sample_id", "macro_id", "pros_id", "src", "tgt",
                     "interp_score", "tags"},
    "additional_info": {"sample_id", "macro_id", "pros_id", "add_id", "output"},
}
LANGUAGE = re.compile(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*")
TERMINAL = "。．.!！?？;；"
SUMMARY_PREFIX = re.compile(r"^\s*(摘要|总结|图片摘要|内容摘要)\s*[:：是为]?\s*")
EXTRA_PREFIX = re.compile(
    r"^\s*(?:(?:对应的译文|译文|翻译结果|翻译|中文翻译|中文)(?:是|为)"
    r"|(?:对应的译文|译文|翻译结果|翻译|中文翻译|中文|translation)\s*[:：])\s*", re.I)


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
    path = PurePosixPath(value) if isinstance(value, str) else None
    require(path is not None and value not in {"", "."}
            and not path.is_absolute() and value == path.as_posix()
            and not any(part in {"", ".", ".."} for part in path.parts)
            and not any(ord(c) < 32 or c == "\\" for c in value)
            and path.suffix.lower() in MEDIA,
            "ids", "sample_id must be a normalized relative image path")


def validate_translation(src, tgt):
    """Keep tgt a bare translation whose sentence-final punctuation mirrors src."""
    source, target = src.rstrip(), tgt.rstrip()
    require(bool(source) and bool(target), "fields", "translation check needs non-empty src and tgt")
    require(not EXTRA_PREFIX.match(target), "translation_extra", "tgt must contain only the translation")
    require(source[-1] in TERMINAL or target[-1] not in TERMINAL, "translation_punctuation",
            "tgt must not add sentence-final punctuation absent from src")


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
        summary = row["summary"]
        string(summary, "summary")
        require("\n" not in summary and "\r" not in summary, "summary", "summary must be a single paragraph")
        require(not SUMMARY_PREFIX.match(summary), "summary", "summary must not start with a label")
        return
    identifier(row["macro_id"], "macro_id", "M")
    if stage == "macro_blocks":
        for field in ("src", "tgt", "ps"):
            string(row[field], field, empty=True)
        require(bool(row["src"]) == bool(row["tgt"]) and (row["src"] or row["ps"]),
                "fields", "provide paired src/tgt, or ps for a textless block")
        if row["src"]:
            validate_translation(row["src"], row["tgt"])
    elif stage == "propositions":
        identifier(row["pros_id"], "pros_id", "P")
        string(row["src"], "src", empty=True)
        string(row["tgt"], "tgt")
        if row["src"]:
            validate_translation(row["src"], row["tgt"])
        low, high = SCORING["interp_score"]["range"]
        require(type(row["interp_score"]) is int and low <= row["interp_score"] <= high,
                "scoring", "interp_score must be an integer from 1 to 5")
        tags = row["tags"]
        require(isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)
                and len(set(tags)) == len(tags) and set(tags) <= STRICT,
                "tags", "tags must contain only distinct red-line tags")
    else:
        identifier(row["add_id"], "add_id", "A")
        if row["pros_id"] not in (None, ""):
            identifier(row["pros_id"], "pros_id", "P")
        string(row["output"], "output")


def validate_proposition_source(row, block, related=()):
    """Keep image-text excerpts separate from facts grounded in the parent's ps."""
    if not row["src"]:
        require(bool(block["ps"]), "source", "a visual proposition needs its parent macro's ps")
        return
    require(bool(block["src"]), "source", "a textless macro cannot supply a nonempty proposition src")
    normalize = lambda value: unicodedata.normalize("NFC", " ".join(value.split()))
    fragments = [normalize(line) for line in row["src"].splitlines() if line.strip()]
    parent = normalize(block["src"])
    sources = [normalize(item["src"]) for item in (block, *related) if item["src"]]
    require(any(fragment in parent for fragment in fragments), "source",
            "proposition src must contain an original-text excerpt from its parent macro")
    require(all(any(fragment in source for source in sources) for fragment in fragments), "source",
            "each src line must be an original-text excerpt; preserve language, words and punctuation")


def validate_links(tables):
    """Validate published rows, even when some samples did not pass all gates."""
    meta, macros, props, adds = set(), {}, {}, set()
    macro_sources = {}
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
                macros[parent] = row
                macro_sources.setdefault(sid, []).append(row)
                continue
            require(parent in macros, "references", "missing macro for a child row")
            if stage == "propositions":
                validate_proposition_source(row, macros[parent], macro_sources[sid])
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
