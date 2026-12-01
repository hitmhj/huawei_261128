"""Crash-safe per-sample stage checkpoints and resumable run manifests."""
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import stat

from .config import canonical_json
from .schema import STAGES, Invalid, keys, parse_json, require, sample_id, validate_row

RUN_VERSION = 2
TERMINAL_FAILURES = {"refusal", "image", "request"}


def fingerprint(value):
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def image_stamp(path):
    meta = path.lstat()
    require(stat.S_ISREG(meta.st_mode), "image", "sample image is no longer a regular file")
    return [meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns]


def common_image_root(images):
    require(bool(images), "image", "no supported images found")
    return Path(os.path.commonpath([str(path.parent.resolve()) for path in images]))


def relative_sample_id(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise Invalid("ids", "image path is outside the image root") from None
    sid = PurePosixPath(*relative.parts).as_posix()
    sample_id(sid)
    return sid


def stable_config(config):
    # Parallelism and budgets affect execution, not annotation semantics.
    variable = {"workers", "max_requests", "production_max_requests"}
    return {key: value for key, value in config.items() if key not in variable}


def write_jsonl(path, records):
    _atomic_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records))


def write_json(path, value):
    _atomic_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def append_jsonl(path, records, *, mode=0o640):
    text = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, mode)
    with os.fdopen(fd, "a", encoding="utf-8", newline="\n") as stream:
        if text:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())


def _atomic_text(path, text):
    path.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class RunStore:
    def __init__(self, output, images, config, *, image_root=None, resume):
        self.output = output
        self.resume = resume
        self.image_root = common_image_root(images) if image_root is None else Path(image_root).resolve()
        require(not output.is_symlink(), "path", "symlinked run directories are not accepted")
        pairs = sorted((relative_sample_id(path, self.image_root), image_stamp(path)) for path in images)
        self.stamps = dict(pairs)
        expected = {"run_version": RUN_VERSION, "config": stable_config(config),
                    "sample_ids": sorted(self.stamps), "image_stamps": self.stamps}
        if output.exists():
            require(resume, "path", "run directory exists; use resume or choose a new output directory")
            require(output.is_dir(), "path", "run output must be a directory")
            manifest_path = output / "manifest.json"
            require(manifest_path.is_file(), "resume", "existing run has no resumable manifest")
            manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
            require(manifest == expected, "resume",
                    "input images, prompt/schema version or semantic configuration changed; use a new run directory")
        else:
            output.mkdir(mode=0o750)
            write_json(output / "manifest.json", expected)
        append_jsonl(output / "events.jsonl", ())
        append_jsonl(output / "macro_diagnostics.jsonl", (), mode=0o600)

    def _path(self, stage, sid):
        return self.output / "checkpoints" / stage / f"{fingerprint(sid)}.json"

    def _context(self, stage, sample, config):
        index = STAGES.index(stage)
        return fingerprint({"run_version": RUN_VERSION, "stage": stage,
                            "config": stable_config(config),
                            "upstream": {name: sample.records.get(name, []) for name in STAGES[:index]}})

    def restore(self, stage, sample, config):
        path = self._path(stage, sample.sid)
        if not path.exists():
            return False
        require(not path.is_symlink(), "resume", "symlinked checkpoints are not accepted")
        checkpoint = parse_json(path.read_text(encoding="utf-8"))
        keys(checkpoint, {"run_version", "stage", "sample_id", "image_stamp", "context",
                          "status", "records", "events", "macro_diagnostics"})
        require(checkpoint["run_version"] == RUN_VERSION and checkpoint["stage"] == stage
                and checkpoint["sample_id"] == sample.sid
                and checkpoint["image_stamp"] == self.stamps[sample.sid],
                "resume", f"incompatible checkpoint: {stage}/{sample.sid}")
        require(checkpoint["status"] in {"accepted", "failed", "blocked"}, "resume", "invalid checkpoint status")
        context_matches = checkpoint["context"] == self._context(stage, sample, config)
        if not context_matches and checkpoint["status"] != "accepted":
            return False  # A repaired upstream stage invalidates old failed/blocked descendants.
        require(context_matches, "resume", f"outdated accepted checkpoint: {stage}/{sample.sid}")
        require(isinstance(checkpoint["records"], list) and isinstance(checkpoint["events"], list)
                and isinstance(checkpoint["macro_diagnostics"], list), "resume", "invalid checkpoint arrays")
        for row in checkpoint["records"]:
            require(row["sample_id"] == sample.sid, "resume", "checkpoint sample mismatch")
            validate_row(stage, row)
        if checkpoint["status"] == "accepted":
            sample.records[stage] = checkpoint["records"]
        sample.events.extend(checkpoint["events"])
        sample.macro_diagnostics.extend(checkpoint["macro_diagnostics"])
        if checkpoint["status"] == "accepted":
            return True
        terminal = any(event.get("status") == "failed" and event.get("code") in TERMINAL_FAILURES
                       for event in checkpoint["events"])
        if terminal:
            return True
        return False

    def save(self, stage, sample, config, events, diagnostics):
        status = "accepted" if stage in sample.records else (
            "blocked" if any(e.get("stage") == stage and e.get("status") == "blocked" for e in events) else "failed")
        value = {"run_version": RUN_VERSION, "stage": stage, "sample_id": sample.sid,
                 "image_stamp": self.stamps[sample.sid], "context": self._context(stage, sample, config),
                 "status": status, "records": sample.records.get(stage, []), "events": events,
                 "macro_diagnostics": diagnostics}
        write_json(self._path(stage, sample.sid), value)
