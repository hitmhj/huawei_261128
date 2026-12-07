"""CLI for seeded, evolving and resumable four-stage annotation."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .api_client import APIClient
from .bundle import BUNDLE_VERSION, apply_lessons, collect_lessons, freeze, load_bundle, load_lessons
from .checkpoints import fingerprint, write_json
from .config import CONFIG_DIR, PROJECT, load_control
from .evolution import EvolutionConfig, evolve
from .model import Fatal, RequestBudget
from .pipeline import Pipeline, discover, run, seed_sample
from .prompts import PROMPTS
from .viewer import build_viewer, make_context
from .schema import Invalid, STAGES, keys, parse_json, require, validate_links, validate_row

PIPELINE_KEYS = {"image_dir", "output_root", "run_name", "prompt_bundle", "lessons", "workers",
                 "max_retries", "resume", "seed", "sample_size", "few_shot", "max_rounds",
                 "min_pass_rate", "max_requests", "production_max_requests"}
API_KEYS = {"model", "judge_model", "model_agent", "sub_account_name",
            "timeout_seconds", "max_image_bytes"}


def bounded(lo, hi):
    def parse(value):
        number = int(value)
        if not lo <= number <= hi:
            raise argparse.ArgumentTypeError(f"must be between {lo} and {hi}")
        return number
    return parse


def pass_rate(value):
    rate = float(value)
    if not 0 < rate <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return rate


def request_limit(value):
    require(value is None or (type(value) is int and value >= 0),
            "config", "request limits must be null or non-negative integers; 0 means unlimited")
    return value or None


def parser():
    p = argparse.ArgumentParser(description="Resumable multilingual image annotation")
    p.add_argument("--config", default="configs/settings.json", help="runtime/API JSON inside configs/")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in [("seed", "sample, annotate and freeze few-shot prompts"),
                            ("produce", "annotate all images with a frozen prompt bundle"),
                            ("evolve", "improve on small batches, freeze, and produce once")]:
        worker = sub.add_parser(name, help=help_text)
        worker.add_argument("--images", help="recursively scanned image directory inside the project")
        worker.add_argument("--out", help="run name or directory under the configured output root")
        worker.add_argument("--workers", type=bounded(1, 64))
        worker.add_argument("--max-retries", type=bounded(0, 8))
        worker.add_argument("--model")
        worker.add_argument("--judge-model")
        worker.add_argument("--max-requests", type=bounded(0, 1_000_000), help="request cap; 0 means unlimited")
        worker.add_argument("--allow-api", action="store_true",
                            help="authorize image/context sharing and API charges")
        worker.add_argument("--fresh", action="store_true", help="require a new output directory")
        worker.add_argument("--no-html", action="store_true", help="skip automatic HTML report generation")
        worker.add_argument(
            "--reuse-upstream-from",
            help="new run directory inherits accepted metadata and macro checkpoints from this old run",
        )
    for command, minimum in [("seed", 1), ("evolve", 2)]:
        seed = sub.choices[command]
        seed.add_argument("--sample-size", type=bounded(minimum, 10000))
        seed.add_argument("--seed", type=int)
        seed.add_argument("--few-shot", type=bounded(1, 8))
        seed.add_argument("--lessons")
    cycle = sub.choices["evolve"]
    cycle.add_argument("--max-rounds", type=bounded(2, 100))
    cycle.add_argument("--min-pass-rate", type=pass_rate)
    cycle.add_argument("--production-max-requests", type=bounded(0, 1_000_000), help="production request cap; 0 means unlimited")
    sub.choices["produce"].add_argument("--prompt-bundle")
    validate = sub.add_parser("validate", help="check JSONL structure and references offline")
    validate.add_argument("--run", required=True)
    viewer = sub.add_parser("viewer", help="build an offline HTML annotation viewer")
    viewer.add_argument("--run", required=True)
    viewer.add_argument("--images", help="override the image root stored in the manifest")
    return p


def inside_project(value):
    path = PROJECT / Path(value)
    resolved = path.resolve()
    require(resolved.is_relative_to(PROJECT), "path", "path is outside the project")
    require(resolved == Path(os.path.abspath(path)), "path", "symlinked paths are not accepted")
    return resolved


def load_settings(value):
    path = inside_project(value)
    require(path.parent == CONFIG_DIR, "path", "settings must be stored directly in configs/")
    settings = parse_json(path.read_text(encoding="utf-8"))
    keys(settings, {"version", "pipeline", "api"})
    require(settings["version"] == 1, "config", "unsupported settings version")
    keys(settings["pipeline"], PIPELINE_KEYS)
    keys(settings["api"], API_KEYS)
    return settings


def output_path(value, root_value):
    root = inside_project(root_value)
    raw = Path(value)
    project_candidate = inside_project(raw)
    output = project_candidate if project_candidate.is_relative_to(root) else inside_project(root / raw)
    require(output != root and output.is_relative_to(root), "path", "run output must be below the output root")
    return output


def read_jsonl(path):
    require(not path.is_symlink(), "path", f"symlinked file is not accepted: {path.name}")
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield parse_json(line)
            except Invalid as exc:
                raise Invalid(exc.code, f"{path.name}:{number}: {exc}") from exc


def validate_output(directory):
    tables = {stage: list(read_jsonl(directory / f"{stage}.jsonl")) for stage in STAGES}
    validate_links(tables)
    return {stage: len(table) for stage, table in tables.items()}


def load_upstream(value):
    """Load accepted metadata and macro records from another run without modifying it."""
    source = inside_project(value)
    manifest_path = source / "manifest.json"
    require(source.is_dir() and manifest_path.is_file(), "resume",
            "upstream source must be an existing run directory with manifest.json")
    manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
    sample_ids = manifest.get("sample_ids")
    require(isinstance(sample_ids, list) and all(isinstance(sid, str) for sid in sample_ids),
            "resume", "upstream manifest has no valid sample_ids")
    reused = {}
    for sid in sample_ids:
        accepted = {}
        for stage in ("metadata", "macro_blocks"):
            checkpoint_path = source / "checkpoints" / stage / f"{fingerprint(sid)}.json"
            if not checkpoint_path.is_file() or checkpoint_path.is_symlink():
                break
            checkpoint = parse_json(checkpoint_path.read_text(encoding="utf-8"))
            if (not isinstance(checkpoint, dict) or checkpoint.get("status") != "accepted"
                    or checkpoint.get("stage") != stage or checkpoint.get("sample_id") != sid
                    or not isinstance(checkpoint.get("records"), list)):
                break
            for row in checkpoint["records"]:
                require(isinstance(row, dict) and row.get("sample_id") == sid,
                        "resume", f"invalid accepted {stage} checkpoint for {sid}")
                validate_row(stage, row)
            accepted[stage] = checkpoint["records"]
        if accepted.keys() == {"metadata", "macro_blocks"}:
            validate_links({**{stage: [] for stage in STAGES}, **accepted})
            reused[sid] = accepted
    require(bool(reused), "resume", "no upstream sample has both accepted metadata and macro_blocks")
    return reused


def pick(args, name, configured):
    value = getattr(args, name, None)
    return configured if value is None else value


def annotate(args, settings):
    require(args.allow_api, "authorization", "pass --allow-api only after approving data sharing and API charges")
    pipeline_settings, api = settings["pipeline"], deepcopy(settings["api"])
    images = inside_project(pick(args, "images", pipeline_settings["image_dir"]))
    output = output_path(pick(args, "out", pipeline_settings["run_name"]), pipeline_settings["output_root"])
    require(not output.is_relative_to(images), "path", "run directory must not be inside the image directory")
    paths = discover(images)
    workers = pick(args, "workers", pipeline_settings["workers"])
    retries = pick(args, "max_retries", pipeline_settings["max_retries"])
    require(type(workers) is int and 1 <= workers <= 64, "config", "workers must be from 1 to 64")
    require(type(retries) is int and 0 <= retries <= 8, "config", "max_retries must be from 0 to 8")
    api["model"] = pick(args, "model", api["model"])
    api["judge_model"] = pick(args, "judge_model", api["judge_model"])
    max_requests = request_limit(pick(args, "max_requests", pipeline_settings["max_requests"]))
    controls = {name: load_control(name)["version"] for name in ("taxonomy", "scoring", "prompts")}
    digests = {name: sha256((CONFIG_DIR / f"{name}.json").read_bytes()).hexdigest() for name in controls}
    config = {"command": args.command, "images": images.relative_to(PROJECT).as_posix(),
              "workers": workers, "max_retries": retries, "max_requests": max_requests,
              "api": {"model": api["model"], "judge_model": api["judge_model"],
                      "model_agent": api["model_agent"]},
              "api_settings_sha256": fingerprint({key: value for key, value in api.items() if key not in {
                  "sub_account_name", "timeout_seconds"}}),
              "bundle_schema_version": BUNDLE_VERSION,
              "control_versions": controls, "control_sha256": digests}
    upstream_reuse = None
    if args.reuse_upstream_from:
        source = inside_project(args.reuse_upstream_from)
        require(source != output and not output.is_relative_to(source),
                "resume", "choose a new output directory outside the upstream source")
        upstream_reuse = load_upstream(source)
        config["upstream_reuse_sha256"] = fingerprint(upstream_reuse)
    examples, previous, evolution_settings = {}, None, None
    resume = pipeline_settings["resume"] and not args.fresh
    if args.command in {"seed", "evolve"}:
        sample_size = pick(args, "sample_size", pipeline_settings["sample_size"])
        seed = pick(args, "seed", pipeline_settings["seed"])
        few_shot = pick(args, "few_shot", pipeline_settings["few_shot"])
        if args.command == "seed":
            paths = seed_sample(paths, sample_size, seed)
        else:
            production_requests = request_limit(pick(args, "production_max_requests", pipeline_settings["production_max_requests"]))
            evolution_settings = EvolutionConfig(
                sample_size, pick(args, "max_rounds", pipeline_settings["max_rounds"]), seed, few_shot,
                pick(args, "min_pass_rate", pipeline_settings["min_pass_rate"]), max_requests,
                production_requests, workers, retries)
            config.update(production_max_requests=production_requests,
                          max_rounds=evolution_settings.max_rounds,
                          min_pass_rate=evolution_settings.min_pass_rate)
        config.update(seed=seed, sample_size=sample_size, few_shot=few_shot)
        lessons_path = pick(args, "lessons", pipeline_settings["lessons"])
        if lessons_path:
            previous, digest = load_lessons(inside_project(lessons_path))
            config["input_lessons_sha256"] = digest
        prompts = apply_lessons(collect_lessons((), previous))
    else:
        bundle_path = pick(args, "prompt_bundle", pipeline_settings["prompt_bundle"])
        require(bundle_path, "config", "produce requires --prompt-bundle or pipeline.prompt_bundle")
        bundle, digest = load_bundle(inside_project(bundle_path))
        prompts, examples = bundle["prompts"], bundle["examples"]
        config["prompt_bundle_sha256"] = digest
        previous = {"error_counts": bundle["error_counts"]}
    output.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
    backend = APIClient(api)
    try:
        if evolution_settings is not None:
            return evolve(paths, output, backend, evolution_settings, config=config,
                          image_root=images, previous=previous, resume=resume, generate_html=not args.no_html,
                          upstream_reuse=upstream_reuse)
        model = backend if max_requests is None else RequestBudget(backend, max_requests)
        samples = run(paths, output, Pipeline(model, prompts, examples, retries=retries),
                      workers, config=config, image_root=images, resume=resume, generate_html=not args.no_html,
                      upstream_reuse=upstream_reuse)
    finally:
        backend.close()
    lessons = collect_lessons(samples, previous)
    write_json(output / "lessons.json", lessons)
    if args.command == "seed":
        bundle = freeze(samples, pick(args, "few_shot", pipeline_settings["few_shot"]), lessons=lessons)
        write_json(output / "prompt_bundle.json", bundle)
        print(f"已冻结每阶段示例数：{len(bundle['examples']['metadata'])}")
    completed = sum(STAGES[-1] in sample.records for sample in samples)
    print(f"运行完成 {completed}/{len(samples)}；结果目录：{output}")
    return 0 if completed == len(samples) else 2


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        settings = load_settings(args.config)
        if args.command in {"validate", "viewer"}:
            output = output_path(args.run, settings["pipeline"]["output_root"])
            if args.command == "validate":
                counts = validate_output(output)
                print(json.dumps({"structurally_valid": True, "rows": counts}, ensure_ascii=False))
                return 0
            manifest_path = output / "manifest.json"
            require(manifest_path.is_file(), "viewer", "run has no manifest.json")
            manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
            image_value = args.images or manifest.get("config", {}).get("images")
            require(image_value, "viewer", "image root is not configured")
            context_path = output / "run_context.json"
            context = (parse_json(context_path.read_text(encoding="utf-8"))
                       if context_path.exists() else make_context(PROMPTS, settings["api"]))
            path = build_viewer(output, image_root=inside_project(image_value), context=context)
            print(path)
            return 0
        return annotate(args, settings)
    except (Invalid, Fatal, ImportError, OSError, UnicodeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
