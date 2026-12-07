"""Bounded mini-batch improvement, freeze, and one full production pass."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import random
import stat

from .bundle import apply_lessons, collect_lessons, freeze
from .checkpoints import RunStore, common_image_root, relative_sample_id
from .model import RequestBudget
from .pipeline import Pipeline, run, write_json
from .schema import STAGES, require


@dataclass(frozen=True)
class EvolutionConfig:
    batch_size: int
    max_rounds: int
    seed: int
    few_shot: int
    min_pass_rate: float
    evolution_requests: int | None
    production_requests: int | None
    workers: int
    retries: int


def sample_batches(images, size, rounds, seed):
    positions = random.Random(seed).sample(range(len(images)), min(len(images), size * rounds))
    for start in range(0, len(positions) - size + 1, size):
        yield [images[i] for i in positions[start:start + size]]


def stamp(path):
    meta = path.lstat()
    require(stat.S_ISREG(meta.st_mode), "image", "sample image is no longer a regular file")
    return (meta.st_dev, meta.st_ino, meta.st_size, meta.st_mtime_ns, meta.st_ctime_ns)


def bundle_digest(bundle):
    # Matches the exact JSON encoding used by write_json().
    text = json.dumps(bundle, ensure_ascii=False, allow_nan=False, indent=2) + chr(10)
    return sha256(text.encode("utf-8")).hexdigest()


def passed(samples):
    return [sample for sample in samples if STAGES[-1] in sample.records]


def exhausted(samples):
    for sample in samples:
        latest = {event["stage"]: event for event in sample.events
                  if event["status"] in {"failed", "blocked"}}
        if any(event["code"] == "budget" and event["status"] == "failed" and stage not in sample.records
               for stage, event in latest.items()):
            return True
    return False


def evolve(images, output, backend, settings, *, config, image_root=None, previous=None, progress=print, resume=False,
           generate_html=True, upstream_reuse=None):
    images = sorted(images)
    image_root = common_image_root(images) if image_root is None else image_root
    batch_size = settings.batch_size
    require(len(images) >= 2 * batch_size, "evolution", "need at least two complete mini-batches")
    RunStore(output, images, config, image_root=image_root, resume=resume)
    evolution_budget = RequestBudget(backend, settings.evolution_requests)
    production_budget = RequestBudget(backend, settings.production_requests)
    report = {"status": "interrupted", "stop_reason": None, "rounds": [], "production": None}
    try:
        return run_cycle(images, output, settings, config, previous, progress,
                         evolution_budget, production_budget, report, resume, image_root, generate_html,
                         upstream_reuse)
    finally:
        report["requests"] = {
            "evolution": {"limit": evolution_budget.limit, "used": evolution_budget.used},
            "production": {"limit": production_budget.limit, "used": production_budget.used},
        }
        write_json(output / "evolution.json", report)


def run_cycle(images, output, settings, config, previous, progress, evolution_budget, production_budget, report, resume, image_root,
              generate_html=True, upstream_reuse=None):
    lessons = collect_lessons((), previous)
    pool = []
    active = None
    frozen = None
    stop = "sample_exhausted"
    for number, batch in enumerate(sample_batches(images, settings.batch_size, settings.max_rounds, settings.seed), 1):
        before = {relative_sample_id(path, image_root): stamp(path) for path in batch}
        round_dir = output / f"round_{number:02d}"
        digest = bundle_digest(active) if active is not None else None
        prompts, examples = (active["prompts"], active["examples"]) if active else (apply_lessons(lessons), {})
        progress(f"进化第 {number} 轮：开始处理 {len(batch)} 张图片")
        first_count = evolution_budget.used
        samples = run(batch, round_dir, Pipeline(evolution_budget, prompts, examples, retries=settings.retries),
                      settings.workers, image_root=image_root, config={**config, "phase": "evolution", "round": number,
                                                "input_bundle_sha256": digest}, progress=progress, resume=resume,
                      generate_html=generate_html,
                      upstream_reuse=upstream_reuse if number == 1 else None)
        require(all(stamp(path) == before[relative_sample_id(path, image_root)] for path in batch), "image",
                "a sampled image changed during annotation; no production bundle was promoted")
        if active is not None:
            write_json(round_dir / "input_prompt_bundle.json", active)
        lessons = collect_lessons(samples, lessons)
        write_json(round_dir / "lessons.json", lessons)
        accepted = passed(samples)
        pass_rate = len(accepted) / len(batch)
        hit_budget = exhausted(samples)
        reached = active is not None and not hit_budget and pass_rate >= settings.min_pass_rate
        summary = {"round": number, "sample_ids": sorted(before), "input_bundle_sha256": digest,
                   "completed": len(accepted), "selected": len(batch), "pass_rate": pass_rate,
                   "requests": evolution_budget.used - first_count, "qualified": reached,
                   "events": dict(Counter(e["status"] for sample in samples for e in sample.events))}
        report["rounds"].append(summary)
        write_json(round_dir / "round.json", summary)
        if reached:
            frozen = active
            winner = (number, before, accepted)
            stop = "quality_threshold"
            break
        if hit_budget or evolution_budget.exhausted:
            stop = "evolution_budget"
            break
        if number == settings.max_rounds:
            stop = "round_limit"
            break
        pool.extend(accepted)
        active = freeze(pool, settings.few_shot, lessons=lessons) if pool else None

    report["stop_reason"] = stop
    write_json(output / "lessons.json", lessons)
    if frozen is None:
        report["status"] = "not_promoted"
        progress(f"进化停止，未进入全量生产：原因={stop}")
        return 1

    number, before, accepted = winner
    digest = bundle_digest(frozen)
    write_json(output / "prompt_bundle.json", frozen)
    report["frozen"] = {"round": number, "sha256": digest, "version": frozen["version"]}
    reuse = {s.sid: s for s in accepted if stamp(s.image) == before[s.sid]}
    progress(f"第 {number} 轮候选已冻结；开始全量生产 {len(images)} 张图片，复用 {len(reuse)} 张")
    samples = run(images, output / "production",
                  Pipeline(production_budget, frozen["prompts"], frozen["examples"], retries=settings.retries),
                  settings.workers, image_root=image_root, config={**config, "phase": "production", "prompt_bundle_sha256": digest,
                                            "reused_round": number, "reused_sample_ids": sorted(reuse)},
                  progress=progress, reuse=reuse, resume=resume, generate_html=generate_html,
                  upstream_reuse=upstream_reuse)
    write_json(output / "production" / "lessons.json", collect_lessons(samples, lessons))
    completed = len(passed(samples))
    full = completed == len(images)
    report["production"] = {"selected": len(images), "completed": completed, "reused": len(reuse),
                            "stop_reason": "completed" if full else (
                                "production_budget" if exhausted(samples) else "sample_failures")}
    report["status"] = "production_complete" if full else "production_partial"
    progress(f"全量生产完成 {completed}/{len(images)}；结果目录 {output / 'production'}")
    return 0 if full else 2
