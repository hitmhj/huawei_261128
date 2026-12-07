#!/usr/bin/env python3
"""Restart from accepted checkpoints, finish annotation, and build submission."""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import sys
import time

import collect_submission as submission
from huawei_annotator.api_client import APIClient
from huawei_annotator.bundle import BUNDLE_VERSION, freeze
from huawei_annotator.checkpoints import (
    RunStore,
    fingerprint,
    relative_sample_id,
    stable_config,
    write_json,
)
from huawei_annotator.config import CONFIG_DIR, PROJECT, load_control
from huawei_annotator.model import Fatal
from huawei_annotator.pipeline import Pipeline, Sample, discover, run
from huawei_annotator.prompts import PROMPTS
from huawei_annotator.schema import (
    Invalid,
    STAGES,
    parse_json,
    require,
    validate_links,
    validate_row,
)


def project_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT / path
    path = Path(path.absolute())
    require(path.is_relative_to(PROJECT), "path", f"路径必须位于项目内：{path}")
    return path


def ask(label, default):
    value = input(f"{label} [{default}]: ").strip()
    return value or str(default)


def relative(path):
    try:
        return path.relative_to(PROJECT).as_posix()
    except ValueError:
        return str(path)


def find_latest_round(output_root):
    if not output_root.is_dir():
        return None
    candidates = []
    for manifest in output_root.rglob("manifest.json"):
        round_dir = manifest.parent
        if not (round_dir / "checkpoints/macro_blocks").is_dir():
            continue
        if any(part.startswith("restart_") for part in round_dir.relative_to(output_root).parts):
            continue
        candidates.append(round_dir)
    return max(candidates, key=lambda path: (path / "manifest.json").stat().st_mtime) if candidates else None


def load_upstream(source):
    manifest_path = source / "manifest.json"
    require(manifest_path.is_file(), "resume", "旧运行目录缺少 manifest.json")
    manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
    sample_ids = manifest.get("sample_ids")
    require(isinstance(sample_ids, list) and all(isinstance(sid, str) for sid in sample_ids),
            "resume", "旧运行 manifest 中没有有效的 sample_ids")
    records = {}
    for sid in sample_ids:
        accepted = {}
        for stage in ("metadata", "macro_blocks"):
            path = source / "checkpoints" / stage / f"{fingerprint(sid)}.json"
            if not path.is_file() or path.is_symlink():
                break
            checkpoint = parse_json(path.read_text(encoding="utf-8"))
            if (checkpoint.get("status") != "accepted"
                    or checkpoint.get("sample_id") != sid
                    or checkpoint.get("stage") != stage
                    or not isinstance(checkpoint.get("records"), list)):
                break
            for row in checkpoint["records"]:
                validate_row(stage, row)
            accepted[stage] = checkpoint["records"]
        if accepted.keys() == {"metadata", "macro_blocks"}:
            validate_links({**{stage: [] for stage in STAGES}, **accepted})
            records[sid] = accepted
    require(bool(records), "resume", "旧运行中没有同时通过元数据和粗块的样本")
    return records


def resolve_image_layout(requested_root, source):
    manifest = parse_json((source / "manifest.json").read_text(encoding="utf-8"))
    source_value = manifest.get("config", {}).get("images")
    requested_paths = discover(requested_root)

    if not isinstance(source_value, str) or not source_value.strip():
        return requested_root, requested_paths

    source_root = project_path(source_value)
    if not source_root.is_dir() or source_root == requested_root:
        return requested_root, requested_paths

    requested_set = {
        path.resolve()
        for path in requested_paths
    }
    selected = [
        path
        for path in discover(source_root)
        if path.resolve() in requested_set
    ]
    if len(selected) != len(requested_paths):
        return requested_root, requested_paths

    print(
        f"样本 ID 基准：{relative(source_root)}，"
        f"只处理 {relative(requested_root)} 下的 {len(selected)} 张图片"
    )
    return source_root, selected


def checkpoint_accepted(source, sid, stage):
    path = source / "checkpoints" / stage / f"{fingerprint(sid)}.json"
    if not path.is_file() or path.is_symlink():
        return False
    try:
        checkpoint = parse_json(path.read_text(encoding="utf-8"))
    except (OSError, Invalid):
        return False
    return (
        checkpoint.get("status") == "accepted"
        and checkpoint.get("sample_id") == sid
        and checkpoint.get("stage") == stage
        and isinstance(checkpoint.get("records"), list)
    )


def summarize_checkpoints(source, paths, image_root):
    sample_ids = [relative_sample_id(path, image_root) for path in paths]
    counts = {
        stage: sum(checkpoint_accepted(source, sid, stage) for sid in sample_ids)
        for stage in STAGES
    }
    complete = sum(
        all(checkpoint_accepted(source, sid, stage) for stage in STAGES)
        for sid in sample_ids
    )
    return counts, complete, len(sample_ids)


def print_counts(title, counts, complete, total):
    labels = {
        "metadata": "元数据",
        "macro_blocks": "粗块",
        "propositions": "原子命题",
        "additional_info": "额外信息",
    }
    print(title)
    for stage in STAGES:
        accepted = counts[stage]
        print(
            f"  {labels[stage]}：已有 {accepted}/{total}，"
            f"剩余 {max(0, total - accepted)}"
        )
    print(f"  四阶段完整：{complete}/{total}，剩余 {max(0, total - complete)}")


def find_resume_output(output_root, image_root, image_paths, expected_config):
    best = None
    if not output_root.is_dir():
        return None

    for path in output_root.glob("restart_*"):
        manifest_path = path / "manifest.json"
        if not path.is_dir() or not manifest_path.is_file():
            continue
        try:
            manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
        except (OSError, Invalid):
            continue
        if manifest.get("config") != stable_config(expected_config):
            continue

        counts, complete, total = summarize_checkpoints(
            path,
            image_paths,
            image_root,
        )
        score = (
            sum(counts.values()),
            counts["additional_info"],
            counts["propositions"],
            counts["macro_blocks"],
            counts["metadata"],
            complete,
        )
        candidate = (score, path.stat().st_mtime_ns, path, counts, complete, total)
        if best is None or candidate[:2] > best[:2]:
            best = candidate

    if best is None:
        return None
    _, _, path, counts, complete, total = best
    return path, counts, complete, total


def merge_restart_checkpoints(output_root, target, expected_config):
    compatible = []
    if not output_root.is_dir() or not target.exists():
        return 0

    for path in output_root.glob("restart_*"):
        manifest_path = path / "manifest.json"
        if not path.is_dir() or not manifest_path.is_file():
            continue
        try:
            manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
        except (OSError, Invalid):
            continue
        if manifest.get("config") == stable_config(expected_config):
            compatible.append(path)

    if target not in compatible:
        return 0

    merged = 0
    for stage in STAGES:
        candidates = {}
        for root in compatible:
            directory = root / "checkpoints" / stage
            if not directory.is_dir():
                continue
            for checkpoint_path in directory.glob("*.json"):
                if checkpoint_path.is_symlink():
                    continue
                try:
                    checkpoint = parse_json(checkpoint_path.read_text(encoding="utf-8"))
                except (OSError, Invalid):
                    continue
                if (
                    checkpoint.get("status") == "accepted"
                    and checkpoint.get("stage") == stage
                    and isinstance(checkpoint.get("records"), list)
                ):
                    candidate = (
                        checkpoint_path.stat().st_mtime_ns,
                        checkpoint_path,
                    )
                    if checkpoint_path.name not in candidates or candidate[0] > candidates[checkpoint_path.name][0]:
                        candidates[checkpoint_path.name] = candidate

        target_directory = target / "checkpoints" / stage
        target_directory.mkdir(parents=True, exist_ok=True)
        for name, (_, source_path) in candidates.items():
            destination = target_directory / name
            if not destination.exists() or destination.read_bytes() != source_path.read_bytes():
                submission.atomic_write(destination, source_path.read_bytes())
                merged += 1

    return merged


def build_config(settings, images, workers, retries, upstream_records):
    api = settings["api"]
    controls = {name: load_control(name)["version"] for name in ("taxonomy", "scoring", "prompts")}
    digests = {
        name: sha256((CONFIG_DIR / f"{name}.json").read_bytes()).hexdigest()
        for name in controls
    }
    return {
        "command": "restart",
        "images": images.relative_to(PROJECT).as_posix(),
        "workers": workers,
        "max_retries": retries,
        "max_requests": None,
        "api": {
            "model": api["model"],
            "judge_model": api["judge_model"],
            "model_agent": api["model_agent"],
        },
        "api_settings_sha256": fingerprint({
            key: value
            for key, value in api.items()
            if key not in {"sub_account_name", "timeout_seconds"}
        }),
        "bundle_schema_version": BUNDLE_VERSION,
        "control_versions": controls,
        "control_sha256": digests,
        "upstream_reuse_sha256": fingerprint(upstream_records),
    }


def install_upstream(output, images, image_root, config, upstream, *, resume):
    store = RunStore(output, images, config, image_root=image_root, resume=resume)
    for path in images:
        sid = relative_sample_id(path, image_root)
        if sid not in upstream:
            continue
        sample = Sample(
            path,
            sample_id=sid,
            records={
                "metadata": list(upstream[sid]["metadata"]),
                "macro_blocks": list(upstream[sid]["macro_blocks"]),
            },
        )
        store.save("metadata", sample, config, [], [])
        store.save("macro_blocks", sample, config, [], [])


def finish(config_path, images, source, output, paths=None):
    settings = submission.load_settings(config_path)
    pipeline = settings["pipeline"]
    retries = pipeline["max_retries"]
    workers = pipeline["workers"]
    paths = list(paths) if paths is not None else discover(images)
    source_counts, source_complete, source_total = summarize_checkpoints(
        source,
        paths,
        images,
    )
    print_counts(
        "旧运行已有结果",
        source_counts,
        source_complete,
        source_total,
    )
    upstream = load_upstream(source)
    current_ids = {
        relative_sample_id(path, images)
        for path in paths
    }
    inherited = len(set(upstream).intersection(current_ids))
    print(
        f"可继承并跳过元数据、粗块调用的样本："
        f"{inherited}/{source_total}"
    )
    config = build_config(settings, images, workers, retries, upstream)
    require(not output.is_relative_to(source) and not source.is_relative_to(output),
            "resume", "新旧运行目录不能相同或互相包含")
    existing = output.exists()
    install_upstream(output, paths, images, config, upstream, resume=existing)

    attempt = 0
    while True:
        attempt += 1
        print(f"\n续跑第 {attempt} 次。")
        backend = None
        try:
            backend = APIClient(settings["api"])
            samples = run(
                paths,
                output,
                Pipeline(backend, PROMPTS, {}, retries=retries),
                workers,
                config=config,
                image_root=images,
                resume=True,
                generate_html=False,
            )
            complete = sum(STAGES[-1] in sample.records for sample in samples)
            if complete == len(samples):
                break
        except Fatal as exc:
            print(
                f"华为 API 或服务暂时失败：{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            print(
                "使用已保存检查点自动重试；按 Ctrl+C 可停止。",
                file=sys.stderr,
            )
            samples = []
        except Invalid as exc:
            if exc.code not in {"connection", "transient_api"}:
                raise
            print(
                f"华为 API 暂时不可用：{exc.code}: {exc}",
                file=sys.stderr,
            )
            print(
                "使用已保存检查点自动重试；按 Ctrl+C 可停止。",
                file=sys.stderr,
            )
            samples = []
        finally:
            if backend is not None:
                backend.close()
        if samples:
            break
        time.sleep(min(30, max(5, attempt * 3)))

    bundle = freeze(samples, pipeline["few_shot"])
    write_json(output / "prompt_bundle.json", bundle)

    new_counts = {
        stage: sum(stage in sample.records for sample in samples)
        for stage in STAGES
    }
    new_complete = sum(
        all(stage in sample.records for stage in STAGES)
        for sample in samples
    )
    print_counts(
        "本次运行结果",
        new_counts,
        new_complete,
        len(samples),
    )

    completed = new_counts[STAGES[-1]]
    print(f"标注完成：{completed}/{len(samples)}")
    return completed == len(samples)


def collect_output(config, source, images, destination):
    settings = submission.load_settings(config)
    target = submission.project_path(destination)
    target.mkdir(parents=True, exist_ok=True)
    copied, missing = [], []
    for name in (*submission.STAGE_FILES, "manifest.json", "summary.json"):
        origin = source / name
        if origin.is_file():
            submission.copy_file(origin, target / name)
            copied.append(name)
        else:
            missing.append(name)

    extra_files = (
        ("run_context.json", source / "run_context.json"),
        ("prompt_bundle.json", source / "prompt_bundle.json"),
        ("prompts.json", CONFIG_DIR / "prompts.json"),
        ("scoring.json", CONFIG_DIR / "scoring.json"),
        ("taxonomy.json", CONFIG_DIR / "taxonomy.json"),
    )
    for name, origin in extra_files:
        if origin.is_file():
            submission.copy_file(origin, target / name)
            copied.append(name)
        else:
            missing.append(name)
    html, completed, total, warnings = submission.build_report(
        source, target, images, require_additional=False
    )
    submission.atomic_write(target / submission.REPORT_NAME, html.encode("utf-8"))
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    readme = submission.build_readme(
        run=source,
        settings=settings,
        copied=copied,
        missing=missing,
        completed=completed,
        total=total,
        require_additional=False,
        generated=generated,
    )
    readme += (
        "\n## 提示词与量表\n\n"
        "- `run_context.json`：本次运行实际使用的标注、质检和返工 Prompt。\n"
        "- `prompt_bundle.json`：本次运行冻结的 Prompt、Few-shot 和错误规则。\n"
        "- `prompts.json`：当前 Prompt 控制文件。\n"
        "- `scoring.json`：摘要、重要度和红线标签量表。\n"
        "- `taxonomy.json`：领域分类枚举。\n"
    )
    submission.atomic_write(target / submission.README_NAME, readme.encode("utf-8"))
    return {"destination": target, "completed": completed, "total": total, "warnings": warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description="继承已有元数据和粗块，续跑并自动生成 submission")
    parser.add_argument("--config", default="configs/settings.json")
    parser.add_argument("--from", dest="source", help="旧 round 目录")
    parser.add_argument("--out", help="output/ 下的新目录名")
    parser.add_argument("--images", help="图片根目录，默认读取配置")
    args = parser.parse_args(argv)

    try:
        settings = submission.load_settings(args.config)
        pipeline = settings["pipeline"]
        output_root = project_path(pipeline["output_root"])
        default_source = find_latest_round(output_root)
        source_value = args.source
        if source_value is None:
            require(default_source is not None, "resume",
                    "未找到已有运行目录；请使用 --from 指定旧 round 目录")
            source_value = relative(default_source)
        source = project_path(source_value)

        image_value = args.images or pipeline["image_dir"]
        if args.images is None:
            image_value = ask("图片根目录", image_value)
        images = project_path(image_value)
        image_root, image_paths = resolve_image_layout(images, source)
        total = len(image_paths)
        require(total <= 10000, "config", "单次续跑最多支持 10000 张图片")

        upstream = load_upstream(source)
        expected_config = build_config(
            settings,
            image_root,
            pipeline["workers"],
            pipeline["max_retries"],
            upstream,
        )

        if args.out:
            output = project_path(output_root / args.out)
        else:
            existing = find_resume_output(
                output_root,
                image_root,
                image_paths,
                expected_config,
            )
            if existing is None:
                out_value = f"restart_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                output = project_path(output_root / out_value)
            else:
                output = existing[0]

        merged = merge_restart_checkpoints(
            output_root,
            output,
            expected_config,
        )

        print(f"旧运行：{relative(source)}")
        print(f"可继承元数据和粗块：{len(upstream)} 张")
        if image_root == images:
            print(f"图片：{relative(images)}，共 {total} 张")
        else:
            print(
                f"图片：{relative(images)}，共 {total} 张；"
                f"样本 ID 使用旧运行根目录 {relative(image_root)}"
            )
        if not output.exists():
            print(f"新运行：{relative(output)}")
        else:
            print(f"恢复续跑目录：{relative(output)}")
            if merged:
                print(f"已从其他兼容续跑目录合并 {merged} 个检查点。")
            merged_counts, merged_complete, merged_total = summarize_checkpoints(
                output,
                image_paths,
                image_root,
            )
            print_counts(
                "合并后续跑目录已有结果",
                merged_counts,
                merged_complete,
                merged_total,
            )
        print("将从原子命题继续，结束后自动生成 submission。")
        complete = finish(
            args.config,
            image_root,
            source,
            output,
            image_paths,
        )
        destination = f"submission/{output.name}"
        result = collect_output(args.config, output, image_root, destination)
        print(f"\nsubmission：{relative(result['destination'])}")
        print(f"HTML：{relative(result['destination'] / submission.REPORT_NAME)}")
        print(f"阶段完整样本：{result['completed']}/{result['total']}")
        return 0 if complete else 2
    except (EOFError, KeyboardInterrupt):
        print("\n已中止。")
        return 130
    except (Invalid, Fatal, OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"续跑失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
