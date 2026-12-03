"""Select representative passing seeds and freeze their prompts and examples."""
from collections import Counter
from hashlib import sha256

from .prompts import ADVICE, LESSON_HEADER, PROMPTS
from .schema import SCORING, STAGES, keys, parse_json, require, sample_id, string

BUNDLE_VERSION = 8


def choose(samples, count):
    remaining = [s for s in samples if STAGES[-1] in s.records]
    selected = []
    def domain(s):
        return s.records["metadata"][0]["domain"]

    for major_only in (True, False):
        key_for = (lambda s: domain(s).split("/")[0]) if major_only else domain
        seen = {key_for(s) for s in selected}
        for s in list(remaining):
            key = key_for(s)
            if key not in seen:
                selected.append(s)
                remaining.remove(s)
                seen.add(key)
                if len(selected) == count:
                    return selected
    return (selected + remaining)[:count]


def demonstrations(s):
    meta = s.data("metadata")[0]
    blocks = s.data("macro_blocks")
    props = s.data("propositions")
    extras = s.data("additional_info")
    strip = lambda data, *fields: {k: v for k, v in data.items() if k not in fields}
    candidate = next((p for p in props if p["summary_required"]), props[0])
    mid = candidate["macro_id"]
    block = next(b for b in blocks if b["macro_id"] == mid)
    return {
        "metadata": ({}, meta),
        "macro_blocks": ({"metadata": meta}, {"macro_blocks": [strip(b, "macro_id") for b in blocks]}),
        "propositions": ({"metadata": meta, "macro_block": block,
                          "related_blocks": [b for b in blocks if b["macro_id"] != mid]},
                         {"propositions": [strip(p, "macro_id", "pros_id") for p in props if p["macro_id"] == mid]}),
        "additional_info": ({"metadata": meta, "macro_blocks": blocks, "propositions": props},
                            {"additional_info": [strip(a, "add_id") for a in extras]}),
    }


def collect_lessons(samples, previous=None):
    """Accumulate only known codes; model-authored free text is not a prompt rule."""
    counts = {stage: Counter() for stage in PROMPTS}
    if previous is not None:
        for stage, errors in previous["error_counts"].items():
            counts[stage].update(errors)
    for sample in samples:
        for event in sample.events:
            if event["status"] in {"attempt_failed", "coverage_failed"} and event["code"] in ADVICE:
                counts[event["stage"]][event["code"]] += 1
    return {"version": 1, "error_counts": {
        stage: dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))
        for stage, counter in counts.items()
    }}


def apply_lessons(lessons):
    prompts = PROMPTS.copy()
    for stage, counts in lessons["error_counts"].items():
        if counts:
            rules = sorted(counts, key=lambda code: (-counts[code], code))
            advice = ["", LESSON_HEADER, *(f"- {ADVICE[code]}" for code in rules)]
            prompts[stage] += chr(10).join(advice)
    return prompts


def validate_lesson_counts(counts, *, historical=False):
    legacy_stages = (set(STAGES) | {"coverage"}, set(PROMPTS) - {"transcription_review"})
    if not (historical and isinstance(counts, dict) and any(counts.keys() == stages for stages in legacy_stages)):
        keys(counts, set(PROMPTS))
    for stage, errors in counts.items():
        require(isinstance(errors, dict) and all(code in ADVICE and type(n) is int and n > 0
                                                 for code, n in errors.items()),
                "bundle", f"invalid lesson counts for {stage}")


def load_lessons(path):
    raw = path.read_bytes()
    lessons = parse_json(raw.decode("utf-8"))
    keys(lessons, {"version", "error_counts"})
    require(type(lessons["version"]) is int and lessons["version"] == 1,
            "bundle", "unsupported lesson file version")
    validate_lesson_counts(lessons["error_counts"], historical=True)
    return lessons, sha256(raw).hexdigest()


def freeze(samples, count, *, lessons=None):
    selected = choose(samples, count)
    require(bool(selected), "seed", "no seed passed all gates; no prompt bundle was frozen")
    lessons = collect_lessons(samples) if lessons is None else lessons
    prompts = apply_lessons(lessons)
    error_counts = lessons["error_counts"]
    examples = {stage: [] for stage in STAGES}
    for s in selected:
        for stage, (inp, output) in demonstrations(s).items():
            examples[stage].append({"sample_id": s.sid, "input": inp, "output": output})
    return {"version": BUNDLE_VERSION, "prompts": prompts, "examples": examples,
            "error_counts": error_counts, "scoring": SCORING}


def load_bundle(path):
    raw = path.read_bytes()
    bundle = parse_json(raw.decode("utf-8"))
    keys(bundle, {"version", "prompts", "examples", "error_counts", "scoring"})
    require(bundle["scoring"] == SCORING, "bundle", "prompt bundle scoring rubric differs from configs/scoring.json")
    require(type(bundle["version"]) is int and bundle["version"] == BUNDLE_VERSION,
            "bundle", "unsupported prompt bundle version; regenerate seed with the current source-text rules")
    keys(bundle["prompts"], set(PROMPTS))
    keys(bundle["examples"], set(STAGES))
    validate_lesson_counts(bundle["error_counts"])
    for stage, prompt in bundle["prompts"].items():
        string(prompt, stage)
    for stage, examples in bundle["examples"].items():
        require(isinstance(examples, list) and bool(examples), "bundle", f"invalid examples for {stage}")
        for example in examples:
            keys(example, {"sample_id", "input", "output"})
            sample_id(example["sample_id"])
            require(isinstance(example["input"], dict) and isinstance(example["output"], dict),
                    "bundle", "invalid input or output in example")
    return bundle, sha256(raw).hexdigest()
