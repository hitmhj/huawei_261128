"""Stage barriers, hard gates, and targeted regeneration."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import random
import time

from .checkpoints import (RunStore, append_jsonl, common_image_root, relative_sample_id,
                            write_json, write_jsonl)
from .model import Model, Rejected, VISION_STAGES
from .prompts import ADVICE
from .schema import (Invalid, MEDIA, SCORING, STAGES, keys, require, rows, sample_id,
                     string, validate_links, validate_proposition_source, validate_row)
from .viewer import STAGE_LABELS, build_viewer, make_context

STATUS_LABELS = {
    "accepted": "通过",
    "failed": "失败",
    "blocked": "上游阻塞",
    "reused": "复用",
    "resumed": "断点恢复",
    "upstream": "继承上游",
    "skipped": "终止跳过",
}


def discover(directory: Path):
    """Find images at any depth without following symlinked files or folders."""
    require(directory.is_dir() and not directory.is_symlink(), "image",
            "image root must be a real directory, not a symlink")
    images = []
    for current, dirs, files in os.walk(directory, topdown=True, followlinks=False):
        base = Path(current)
        dirs[:] = sorted(name for name in dirs if not (base / name).is_symlink())
        for name in sorted(files):
            path = base / name
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in MEDIA:
                continue
            sample_id(relative_sample_id(path, directory))
            images.append(path)
    require(bool(images), "image", "no supported images found recursively")
    return images


def seed_sample(images, count, rng_seed):
    ordered_images = sorted(images)
    return random.Random(rng_seed).sample(ordered_images, min(count, len(ordered_images)))


def no_sample_id(row):
    return {k: v for k, v in row.items() if k != "sample_id"}


@dataclass
class Sample:
    image: Path
    sample_id: str | None = None
    records: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    macro_diagnostics: list = field(default_factory=list)

    @property
    def sid(self):
        return self.sample_id or self.image.name

    def data(self, stage):
        return [no_sample_id(row) for row in self.records[stage]]

    def note(self, stage, status, code, **context):
        self.events.append({"sample_id": self.sid, "stage": stage, "status": status,
                            "code": code, **context})


def macro_issue(issue, block):
    severity = issue["severity"]
    require(severity in ("error", "hint", "uncertain"), "fields", "invalid macro issue severity")
    evidence = issue["evidence"]
    if evidence is not None:
        keys(evidence, {"field", "quote", "observed"})
        require(evidence["field"] in ("src", "tgt", "ps"), "fields", "macro evidence must identify a text field")
        for key in ("quote", "observed"):
            string(evidence[key], key, empty=True)
    downgrade = None
    if severity == "error":
        if evidence is None or not evidence["observed"]:
            downgrade = "missing_evidence"
        else:
            text, quote = block[evidence["field"]], evidence["quote"]
            if (quote and quote not in text) or (not quote and text):
                downgrade = "quote_mismatch"
    return {**issue, "reported_severity": severity,
            "severity": "uncertain" if downgrade else severity, "downgrade": downgrade}


def parse_review(value, blocks, *, kinds=(), macro=False):
    keys(value, {"reviewed_macro_ids", "issues"})
    reviewed, issues = value["reviewed_macro_ids"], value["issues"]
    require(isinstance(reviewed, list) and all(isinstance(mid, str) for mid in reviewed)
            and len(reviewed) == len(blocks) and set(reviewed) == set(blocks),
            "references", "judge must review every macro ID exactly once")
    require(isinstance(issues, list), "fields", "issues must be an array")
    seen, parsed = set(), []
    fields = {"macro_id", "reason"}
    if macro:
        fields |= {"severity", "evidence"}
    elif kinds:
        fields |= {"related_macro_ids", "kind"}
    for issue in issues:
        keys(issue, fields)
        mid = issue["macro_id"]
        require(isinstance(mid, str) and mid in blocks and mid not in seen,
                "references", "judge issue must uniquely reference a known macro")
        if kinds:
            require(issue["kind"] in kinds, "fields", "issue kind must be coverage or unsupported")
            related = issue["related_macro_ids"]
            require(isinstance(related, list)
                    and all(isinstance(r, str) and r in blocks and r != mid for r in related)
                    and len(set(related)) == len(related), "references",
                    "judge related_macro_ids must reference other distinct known macros")
        seen.add(mid)
        string(issue["reason"], "reason")
        parsed.append(macro_issue(issue, blocks[mid]) if macro else issue)
    return parsed


def parse_macro_review(value, blocks):
    keys(value, {"reviewed_macro_ids", "issues", "transcription_checks"})
    issues = parse_review({k: value[k] for k in ("reviewed_macro_ids", "issues")}, blocks, macro=True)
    targets = {}
    for item in rows({"transcription_checks": value["transcription_checks"]}, "transcription_checks"):
        keys(item, {"macro_id", "region"})
        mid = item["macro_id"]
        require(isinstance(mid, str) and mid in blocks and mid not in targets,
                "references", "transcription check must uniquely reference a known macro")
        string(item["region"], "region")
        targets[mid] = item["region"]
    return issues, targets


def parse_transcription_review(value, targets, blocks):
    result = {}
    for item in rows(value, "readings", nonempty=True):
        keys(item, {"macro_id", "quote", "reading", "reason"})
        mid = item["macro_id"]
        require(isinstance(mid, str) and mid in targets and mid not in result,
                "references", "reading must uniquely reference a requested macro")
        quote, reading = item["quote"], item["reading"]
        string(quote, "quote", empty=True)
        string(reading, "reading", empty=True)
        string(item["reason"], "reason")
        src = blocks[mid]["src"]
        valid_quote = quote in src if quote else not reading or not src
        require(valid_quote, "references", "transcription quote does not match the current source")
        if not reading:
            status = "unclear"
        elif reading.split() == quote.split():
            status = "match"
        else:
            status = "different"
        result[mid] = {**item, "status": status}
    require(result.keys() == targets.keys(), "references", "transcription reviewer must return every requested macro")
    return result


def parse_summary_review(value, summary):
    """Only unsupported extra information counts; quotes must come from the summary."""
    issues = []
    for issue in rows(value, "issues"):
        keys(issue, {"quote", "reason"})
        string(issue["quote"], "quote")
        string(issue["reason"], "reason")
        require(issue["quote"] in summary, "references", "summary review quote must come from the summary")
        issues.append(issue)
    return issues


class Pipeline:
    def __init__(self, model: Model, prompts, examples, *, retries):
        self.model = model
        self.prompts = prompts
        self.examples = examples
        self.retries = retries

    def ask(self, s, stage, data, parse, *, repair=None):
        payload = {"input": data}
        if stage == "propositions":
            payload["scoring_rubric"] = SCORING
        examples = [no_sample_id(e) for e in self.examples.get(stage, ()) if e["sample_id"] != s.sid]
        if examples:
            payload["few_shot"] = examples
        if repair is not None:
            payload["coverage_feedback"] = repair
        for attempt in range(1, self.retries + 2):
            try:
                response = self.model.complete(stage, self.prompts[stage], payload.copy(),
                                               s.image if stage in VISION_STAGES else None)
                return parse(response)
            except Rejected:
                raise
            except Invalid as exc:
                s.note(stage, "attempt_failed", exc.code, attempt=attempt,
                       **({"macro_id": data["macro_block"]["macro_id"]} if stage == "propositions" else {}))
                if attempt > self.retries:
                    raise
                payload["previous_error"] = {"code": exc.code, "detail": str(exc),
                                             "rule": ADVICE.get(exc.code, "")}
                if exc.code in {"connection", "transient_api"}:
                    time.sleep(min(30, 2 ** min(attempt, 5)) + random.random())

    def metadata(self, s):
        def parse(value):
            keys(value, {"lang", "domain", "summary"})
            row = {"sample_id": s.sid, **value}
            validate_row("metadata", row)
            return [row]

        feedback = None
        for review in range(1, self.retries + 2):
            result = self.ask(s, "metadata", {}, parse, repair=feedback)
            issues = self.ask(s, "summary_review", {"metadata": no_sample_id(result[0])},
                              lambda value: parse_summary_review(value, result[0]["summary"]))
            if not issues:
                return result
            s.note("metadata", "coverage_failed", "summary_grounding", review=review)
            if review > self.retries:
                raise Invalid("summary_grounding", "summary adds information the image does not support")
            feedback = "；".join(issue["reason"] for issue in issues)

    def macro_blocks(self, s):
        def parse(value):
            result = []
            for i, item in enumerate(rows(value, "macro_blocks", nonempty=True), 1):
                keys(item, {"src", "tgt", "ps"})
                row = {"sample_id": s.sid, "macro_id": f"M{i}", **item}
                validate_row("macro_blocks", row)
                result.append(row)
            return result
        metadata = s.data("metadata")[0]
        blocks = {row["macro_id"]: row for row in self.ask(s, "macro_blocks", {"metadata": metadata}, parse)}
        pending, confirm = [], {}
        for review in range(1, self.retries + 2):
            data = {"metadata": metadata, "macro_blocks": [no_sample_id(row) for row in blocks.values()]}
            try:
                issues, targets = self.ask(s, "macro_review", data, lambda value: parse_macro_review(value, blocks))
                targets.update(confirm)
                differences, unresolved = self.review_transcriptions(s, blocks, targets, review)
            except Invalid as exc:
                for entry in pending:
                    entry.update(recheck="unavailable", recheck_error=exc.code)
                raise
            issues = [issue for issue in issues if issue["macro_id"] not in differences] + list(differences.values())
            blocking = [issue for issue in issues if issue["severity"] == "error"]
            affected = [issue["macro_id"] for issue in blocking]
            for entry in pending:
                mid = entry["macro_id"]
                entry["recheck"] = "unavailable" if mid in unresolved else (
                    "flagged" if mid in affected else "not_flagged")
            pending = []
            for issue in issues:
                is_error = issue["severity"] == "error"
                entry = {**issue, "sample_id": s.sid, "review": review,
                         "before": self.macro_text(blocks[issue["macro_id"]]), "after": None,
                         "repair": "not_attempted" if is_error else "not_applicable", "recheck": None}
                s.macro_diagnostics.append(entry)
                if is_error:
                    pending.append(entry)
            if differences:
                s.note("macro_blocks", "coverage_failed", "transcription_grounding", review=review,
                       macro_ids=list(differences))
            other_errors = [mid for mid in affected if mid not in differences]
            if other_errors:
                s.note("macro_blocks", "coverage_failed", "macro_grounding", review=review, macro_ids=other_errors)
            if unresolved:
                for entry in pending:
                    entry.update(repair="not_attempted", repair_error="transcription_unresolved")
                raise Invalid("transcription_unresolved", f"could not verify critical source text in {', '.join(unresolved)}")
            if not blocking:
                return list(blocks.values())
            if review > self.retries:
                for entry in pending:
                    entry["repair"] = "retry_exhausted"
                raise Invalid("macro_grounding", f"unresolved macro issues in {', '.join(affected)}")
            try:
                repaired = self.repair_macros(s, metadata, blocks, blocking)
            except Invalid as exc:
                for entry in pending:
                    entry.update(repair="failed", repair_error=exc.code)
                raise
            for entry in pending:
                entry.update(after=self.macro_text(repaired[entry["macro_id"]]), repair="generated")
            blocks.update(repaired)
            confirm = {mid: targets[mid] for mid in affected if mid in targets}

    def review_transcriptions(self, s, blocks, targets, review):
        if not targets:
            return {}, []
        data = {"targets": [{"macro_id": mid, "region": region, "src": blocks[mid]["src"]}
                            for mid, region in targets.items()]}
        reads = self.ask(s, "transcription_review", data,
                         lambda value: parse_transcription_review(value, targets, blocks))
        differences, unresolved = {}, []
        for mid, reading in reads.items():
            status = reading["status"]
            severity = {"match": "hint", "different": "error", "unclear": "uncertain"}[status]
            evidence = {"field": "src", "quote": reading["quote"], "observed": reading["reading"]}
            record = {"macro_id": mid, "severity": severity, "reported_severity": severity,
                      "downgrade": None, "source": "transcription_review", "transcription_status": status,
                      "region": targets[mid], "reason": reading["reason"], "evidence": evidence}
            if status == "different":
                differences[mid] = record
            else:
                s.macro_diagnostics.append({**record, "sample_id": s.sid, "review": review,
                                            "before": self.macro_text(blocks[mid]), "after": None,
                                            "repair": "not_applicable", "recheck": None})
                if status == "unclear":
                    unresolved.append(mid)
        return differences, unresolved

    @staticmethod
    def macro_text(row):
        return {key: row[key] for key in ("src", "tgt", "ps")}

    def repair_macros(self, s, metadata, blocks, issues):
        affected = {issue["macro_id"] for issue in issues}

        def parse(value):
            repaired = {}
            for item in rows(value, "macro_blocks", nonempty=True):
                keys(item, {"macro_id", "src", "tgt", "ps"})
                mid = item["macro_id"]
                require(isinstance(mid, str) and mid in affected and mid not in repaired,
                        "references", "repair must not add, duplicate or change macro IDs")
                row = {"sample_id": s.sid, **item}
                validate_row("macro_blocks", row)
                repaired[mid] = row
            require(repaired.keys() == affected, "references", "repair must return every flagged macro ID")
            return repaired

        data = {"metadata": metadata, "macro_blocks": [no_sample_id(row) for mid, row in blocks.items()
                                                      if mid in affected], "issues": issues}
        return self.ask(s, "macro_repair", data, parse)

    def block_propositions(self, s, block, related=(), repair=None):
        mid = block["macro_id"]

        def parse(value):
            result = rows(value, "propositions", nonempty=True)
            for i, item in enumerate(result, 1):
                keys(item, {"src", "tgt", "interp_score", "tags"})
                validate_row("propositions", {"sample_id": s.sid, "macro_id": mid,
                                               "pros_id": f"P{i}", **item})
                validate_proposition_source(item, block, related)
            return result

        data = {"metadata": s.data("metadata")[0], "macro_block": block,
                "related_blocks": list(related)}
        return self.ask(s, "propositions", data, parse, repair=repair)

    def propositions(self, s):
        blocks = {b["macro_id"]: b for b in s.data("macro_blocks")}
        candidates = {mid: self.block_propositions(s, block) for mid, block in blocks.items()}

        for review in range(1, self.retries + 2):
            raw = [{"macro_id": mid, **prop} for mid, props in candidates.items() for prop in props]
            result = [{"sample_id": s.sid, "pros_id": f"P{i}", **prop}
                      for i, prop in enumerate(raw, 1)]
            data = {"metadata": s.data("metadata")[0], "macro_blocks": list(blocks.values()),
                    "propositions": [no_sample_id(row) for row in result]}
            issues = self.ask(s, "coverage", data,
                              lambda value: parse_review(value, blocks, kinds=("coverage", "unsupported", "translation")))
            if not issues:
                return result
            issues_by_kind = {}
            for issue in issues:
                issues_by_kind.setdefault(issue["kind"], []).append(issue["macro_id"])
            for kind, affected in issues_by_kind.items():
                s.note("propositions", "coverage_failed", kind, review=review, macro_ids=affected)
            if review > self.retries:
                code = next((kind for kind in ("unsupported", "translation", "coverage")
                             if kind in issues_by_kind), "coverage")
                affected = ", ".join(issue["macro_id"] for issue in issues)
                raise Invalid(code, f"unresolved proposition review issues in {affected}")
            for issue in issues:
                mid = issue["macro_id"]
                related = [blocks[r] for r in issue["related_macro_ids"]]
                candidates[mid] = self.block_propositions(s, blocks[mid], related,
                                                         repair=issue["reason"])

    def additional_info(self, s):
        parents = {stage: s.records[stage] for stage in STAGES[:-1]}

        def parse(value):
            result = []
            for i, item in enumerate(rows(value, "additional_info"), 1):
                keys(item, {"macro_id", "pros_id", "output"})
                if item["pros_id"] == "":
                    item = {**item, "pros_id": None}
                result.append({"sample_id": s.sid, "add_id": f"A{i}", **item})
            validate_links({**parents, "additional_info": result})
            return result

        data = {stage: s.data(stage) for stage in STAGES[:-1]}
        data["metadata"] = data["metadata"][0]
        return self.ask(s, "additional_info", data, parse)

    def apply(self, stage, s):
        previous = STAGES[STAGES.index(stage) - 1]
        if stage != STAGES[0] and previous not in s.records:
            s.note(stage, "blocked", "upstream", blocked_by=previous)
        else:
            try:
                s.records[stage] = getattr(self, stage)(s)
            except Invalid as exc:
                s.note(stage, "failed", exc.code, detail=str(exc))
        return s


def completed(pool, function, items, limit):
    """Submit a bounded window and yield results as they finish."""
    pending = set()
    iterator = iter(items)
    sentinel = object()
    try:
        for _ in range(limit):
            item = next(iterator, sentinel)
            if item is sentinel:
                break
            pending.add(pool.submit(function, item))
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pending.remove(future)
                yield future.result()
                item = next(iterator, sentinel)
                if item is not sentinel:
                    pending.add(pool.submit(function, item))
    finally:
        for future in pending:
            future.cancel()


def run(images, output, pipeline, workers, *, config, image_root=None, progress=print, reuse=None, resume=False,
        generate_html=True, upstream_reuse=None):
    """Run each stage in parallel and restart from validated per-sample checkpoints."""
    reuse = {} if reuse is None else reuse
    upstream_reuse = {} if upstream_reuse is None else upstream_reuse
    image_root = common_image_root(images) if image_root is None else Path(image_root).resolve()
    store = RunStore(output, images, config, image_root=image_root, resume=resume)
    context = make_context(pipeline.prompts, config.get("api", {}))
    write_json(output / "run_context.json", context)
    samples = []
    for path in images:
        sid = relative_sample_id(path, image_root)
        if sid in reuse:
            previous = reuse[sid]
            require(previous.image == path and set(previous.records) == set(STAGES),
                    "reuse", "reused rows must be a complete sample from the same image")
            samples.append(Sample(path, sample_id=sid, records=previous.records.copy()))
        else:
            records = {stage: list(rows) for stage, rows in upstream_reuse.get(sid, {}).items()}
            samples.append(Sample(path, sample_id=sid, records=records))
    require(reuse.keys() <= {s.sid for s in samples}, "reuse", "reused sample is not in this run")
    require(upstream_reuse.keys() <= {s.sid for s in samples}, "reuse", "upstream sample is not in this run")
    counts = {}
    with (output / "progress.log").open("a", encoding="utf-8", buffering=1) as progress_log, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        def emit(message):
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            line = f"{stamp} {message}"
            progress(line)
            progress_log.write(line + "\n")
            progress_log.flush()

        emit(f"运行开始 | 输出目录={output} | 图片目录={image_root} | 样本数={len(samples)} "
             f"| 并发数={workers} | 模型={config.get('api', {}).get('model', '未知')}")
        for stage in STAGES:
            stage_started = time.monotonic()
            label = STAGE_LABELS[stage]
            emit(f"阶段 {label} 开始 | 总数={len(samples)} | 并发数={workers}")
            stage_events = []
            outcomes = Counter()
            resolved = 0

            def apply(s):
                started = time.monotonic()
                event_start, diagnostic_start = len(s.events), len(s.macro_diagnostics)
                if s.sid in reuse:
                    store.save(stage, s, config, [], [])
                    return s, event_start, "reused", "", time.monotonic() - started
                if stage in s.records and stage in upstream_reuse.get(s.sid, {}):
                    store.save(stage, s, config, [], [])
                    return s, event_start, "upstream", "", time.monotonic() - started
                if store.restore(stage, s, config):
                    if stage in s.records:
                        return s, event_start, "resumed", "", time.monotonic() - started
                    code = s.events[-1]["code"] if s.events else "checkpoint"
                    return s, event_start, "skipped", code, time.monotonic() - started
                try:
                    result = pipeline.apply(stage, s)
                finally:
                    store.save(stage, s, config, s.events[event_start:],
                               s.macro_diagnostics[diagnostic_start:])
                if stage in s.records:
                    status, code = "accepted", ""
                elif s.events:
                    status, code = s.events[-1]["status"], s.events[-1]["code"]
                else:
                    status, code = "failed", "unknown"
                return result, event_start, status, code, time.monotonic() - started

            for s, start, status, code, elapsed in completed(
                    pool, apply, samples, max(workers, 2 * workers)):
                resolved += 1
                outcomes[status] += 1
                suffix = f" | 错误码={code}" if code else ""
                emit(f"阶段 {label} 进度 {resolved}/{len(samples)} "
                     f"| 状态={STATUS_LABELS.get(status, status)} | 样本={s.sid} "
                     f"| 耗时={elapsed:.2f}秒{suffix}")
                append_jsonl(output / "events.jsonl", s.events[start:])
                stage_events.extend(s.events[start:])
                if s.macro_diagnostics:
                    append_jsonl(output / "macro_diagnostics.jsonl", s.macro_diagnostics, mode=0o600)
                    s.macro_diagnostics.clear()
            write_jsonl(output / f"{stage}.jsonl", (row for s in samples for row in s.records.get(stage, ())))
            stats = Counter(e["status"] for e in stage_events)
            counts[stage] = {"accepted": sum(stage in s.records for s in samples),
                             "failed": stats["failed"], "blocked": stats["blocked"],
                             "reused": outcomes["reused"], "resumed": outcomes["resumed"],
                             "upstream": outcomes["upstream"],
                             "skipped": outcomes["skipped"]}
            emit(f"阶段 {label} 完成 | 耗时={time.monotonic() - stage_started:.2f}秒 "
                 f"| 通过={counts[stage]['accepted']} | 失败={counts[stage]['failed']} "
                 f"| 上游阻塞={counts[stage]['blocked']} | 复用={counts[stage]['reused']} "
                 f"| 断点恢复={counts[stage]['resumed']} | 继承上游={counts[stage]['upstream']} "
                 f"| 终止跳过={counts[stage]['skipped']}")
    tables = {stage: [row for s in samples for row in s.records.get(stage, ())] for stage in STAGES}
    validate_links(tables)
    write_jsonl(output / "failures.jsonl", (e for s in samples for e in s.events
                                             if e["status"] in {"failed", "blocked"}))
    write_json(output / "summary.json", {"selected": len(samples), "stages": counts,
                                         "completed": counts[STAGES[-1]]["accepted"]})
    if generate_html:
        viewer = build_viewer(output, image_root=image_root, context=context)
        destination = f"审阅页面={viewer}"
    else:
        destination = f"HTML生成=跳过 | 结果目录={output}"
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    final_line = (f"{stamp} 运行完成 | 完成={counts[STAGES[-1]]['accepted']}/{len(samples)} "
                  f"| {destination}")
    progress(final_line)
    with (output / "progress.log").open("a", encoding="utf-8") as stream:
        stream.write(final_line + "\n")
    return samples
