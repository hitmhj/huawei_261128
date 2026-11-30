"""CLI for prompt seeding, production and offline JSONL validation."""
import argparse
import json
import os
from pathlib import Path
import sys

from .bundle import apply_lessons, collect_lessons, freeze, load_bundle, load_lessons
from .deepseek import DEFAULT_DEEPSEEK_MODEL, DeepSeek
from .evolution import EvolutionConfig, evolve
from .model import Claude, DEFAULT_MODEL, Fatal, RequestBudget
from .pipeline import Pipeline, discover, run, seed_sample, write_json
from .schema import Invalid, STAGES, parse_json, require, validate_links

PROJECT = Path(__file__).resolve().parents[1]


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


def parser():
    p = argparse.ArgumentParser(description="Stage-gated multilingual image annotation")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_text in [("seed", "sample, annotate and freeze few-shot prompts"),
                            ("produce", "annotate the full flat image directory"),
                            ("evolve", "improve on small batches, freeze, and produce once")]:
        worker = sub.add_parser(name, help=help_text)
        worker.add_argument("--images", default="images", help="flat image directory inside the project")
        worker.add_argument("--out", required=True, help="new run directory inside the project")
        worker.add_argument("--workers", type=bounded(1, 32), default=4)
        worker.add_argument("--max-retries", type=bounded(0, 8), default=2)
        worker.add_argument("--max-tokens", type=bounded(256, 128000), default=16000)
        worker.add_argument("--provider", choices=("claude", "deepseek"), default="claude")
        worker.add_argument("--model", help="defaults to the provider's vision model")
        worker.add_argument("--judge-model", help="defaults to the provider's default model")
        worker.add_argument("--max-requests", type=bounded(1, 1_000_000), help="hard limit on client requests, including retries")
        worker.add_argument("--effort", choices=("low", "medium", "high"), default="medium")
        worker.add_argument("--no-fallback", action="store_true")
        worker.add_argument("--allow-api", action="store_true", help="authorize sharing input with the API and incurring charges")
    for command, minimum, default in [("seed", 1, 12), ("evolve", 2, 2)]:
        seed = sub.choices[command]
        seed.add_argument("--sample-size", type=bounded(minimum, 10000), default=default)
        seed.add_argument("--seed", type=int, default=0)
        seed.add_argument("--few-shot", type=bounded(1, 8), default=3)
        seed.add_argument("--lessons", help="apply a previous run's lessons.json before generation")
    cycle = sub.choices["evolve"]
    cycle.add_argument("--max-rounds", type=bounded(2, 100), default=3)
    cycle.add_argument("--min-pass-rate", type=pass_rate, default=1.0)
    cycle.add_argument("--production-max-requests", type=bounded(1, 1_000_000), required=True)
    sub.choices["produce"].add_argument("--prompt-bundle", required=True)
    sub.add_parser("validate", help="check JSONL structure and references offline").add_argument("--run", required=True)
    return p


def inside_project(value):
    path = PROJECT / value
    # Refuse aliases so the input/output locations in the manifest are unambiguous.
    resolved = path.resolve()
    require(resolved.is_relative_to(PROJECT), "path", "path is outside the project")
    require(resolved == Path(os.path.abspath(path)), "path", "symlinked paths are not accepted")
    return resolved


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


def annotate(args):
    require(args.allow_api, "authorization", "pass --allow-api only after approving data sharing and API charges")
    require(bool(os.environ.get("SLURM_JOB_ID")), "slurm", "run annotation within an approved Slurm job")
    images = inside_project(args.images)
    output = inside_project(args.out)
    require(not output.exists(), "path", "run directory must not already exist")
    require(not output.is_relative_to(images), "path", "run directory must not be inside the flat image directory")
    paths = discover(images)
    use_deepseek = args.provider == "deepseek"
    default_model = DEFAULT_DEEPSEEK_MODEL if use_deepseek else DEFAULT_MODEL
    model_name = args.model or default_model
    judge_model = args.judge_model or default_model
    config = {"command": args.command, "images": images.relative_to(PROJECT).as_posix(),
              "provider": args.provider, "model": model_name, "judge_model": judge_model,
              "effort": None if use_deepseek else args.effort,
              "workers": args.workers, "max_retries": args.max_retries, "max_tokens": args.max_tokens,
              "max_requests": args.max_requests,
              "server_fallback": not use_deepseek and not args.no_fallback}
    examples = {}
    previous = None
    settings = None
    if args.command in {"seed", "evolve"}:
        if args.command == "seed":
            paths = seed_sample(paths, args.sample_size, args.seed)
        else:
            require(args.max_requests is not None, "budget", "evolve requires an explicit --max-requests budget")
            require(len(paths) >= 2 * args.sample_size, "evolution", "need at least two complete mini-batches")
            settings = EvolutionConfig(args.sample_size, args.max_rounds, args.seed, args.few_shot,
                                       args.min_pass_rate, args.max_requests, args.production_max_requests,
                                       args.workers, args.max_retries)
            config.update(max_rounds=args.max_rounds, min_pass_rate=args.min_pass_rate,
                          production_max_requests=args.production_max_requests)
        config.update(seed=args.seed, sample_size=args.sample_size, few_shot=args.few_shot)
        if args.lessons:
            previous, digest = load_lessons(inside_project(args.lessons))
            config["input_lessons_sha256"] = digest
        prompts = apply_lessons(collect_lessons((), previous))
    else:
        bundle, digest = load_bundle(inside_project(args.prompt_bundle))
        prompts, examples = bundle["prompts"], bundle["examples"]
        config["prompt_bundle_sha256"] = digest
        previous = {"error_counts": bundle["error_counts"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    if use_deepseek:
        backend = DeepSeek(model=model_name, judge_model=judge_model, max_tokens=args.max_tokens)
    else:
        backend = Claude(model=model_name, judge_model=judge_model, max_tokens=args.max_tokens,
                         effort=args.effort, fallback=not args.no_fallback)
    try:
        if settings is not None:
            return evolve(paths, output, backend, settings, config=config, previous=previous)
        model = backend if args.max_requests is None else RequestBudget(backend, args.max_requests)
        samples = run(paths, output, Pipeline(model, prompts, examples, retries=args.max_retries),
                      args.workers, config=config)
    finally:
        backend.close()
    lessons = collect_lessons(samples, previous)
    write_json(output / "lessons.json", lessons)
    if args.command == "seed":
        bundle = freeze(samples, args.few_shot, lessons=lessons)
        write_json(output / "prompt_bundle.json", bundle)
        print(f"Frozen examples per stage: {len(bundle['examples']['metadata'])}")
    completed = sum(STAGES[-1] in sample.records for sample in samples)
    print(f"Completed {completed}/{len(samples)}; results in {output}")
    return 0 if completed == len(samples) else 2


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "validate":
            counts = validate_output(inside_project(args.run))
            print(json.dumps({"structurally_valid": True, "rows": counts}, ensure_ascii=False))
            return 0
        return annotate(args)
    except (Invalid, Fatal, ImportError, OSError, UnicodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
