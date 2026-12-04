#!/usr/bin/env python3
"""Collect finished stage artifacts into a submission/ folder next to output/.

The folder holds the four stage JSONL files, the run manifest and summary, one
review page that embeds the stage artifacts as text (images stay relative
links) and a readme.md describing the content.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import export_checkpoints_html as exporter

PROJECT = Path(__file__).resolve().parent
DESTINATION = "submission"
REPORT_NAME = "checkpoint_preview.html"
README_NAME = "readme.md"
REQUIRED = ("manifest.json", "metadata.jsonl", "macro_blocks.jsonl", "propositions.jsonl")
OPTIONAL = ("additional_info.jsonl", "summary.json")
STAGE_FILES = ("metadata.jsonl", "macro_blocks.jsonl", "propositions.jsonl", "additional_info.jsonl")


def project_path(value):
    # Keep the intended directory layout, including an image-root symlink's name.
    path = Path(os.path.abspath(PROJECT / Path(value).expanduser()))
    try:
        path.relative_to(PROJECT)
    except ValueError:
        raise ValueError("路径必须位于脚本所在的项目目录内") from None
    return path


def load_settings(config):
    settings = exporter.read_json(project_path(config))
    pipeline = settings["pipeline"]
    for key in ("output_root", "run_name", "image_dir"):
        if key not in pipeline:
            raise ValueError(f"配置缺少 pipeline.{key}")
    return settings


def resolve_run(settings, override=None):
    """Use this run's directory; prefer its full production pass when present."""
    if override:
        return project_path(override)
    pipeline = settings["pipeline"]
    base = project_path(Path(pipeline["output_root"]) / pipeline["run_name"])
    production = base / "production"
    if (production / "manifest.json").is_file():
        return production
    return base


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def copy_file(source, target):
    atomic_write(target, source.read_bytes())


def build_report(run, destination, images, *, require_additional):
    """Reuse the checkpoint exporter so the page embeds artifacts, not images."""
    samples, total, api, warnings = exporter.collect(run, require_additional)
    for sid, sample in samples.items():
        image = images.joinpath(*PurePosixPath(sid).parts)
        sample["image"] = quote(os.path.relpath(image, destination).replace(os.sep, "/"), safe="/")
    data = {"samples": samples, "total": total, "api": api,
            "required_stages": 4 if require_additional else 3,
            "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
            "run": run.relative_to(PROJECT).as_posix(), "warnings": len(warnings)}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    return exporter.TEMPLATE.replace("__DATA__", encoded), len(samples), total, warnings


def build_readme(*, run, settings, copied, missing, completed, total, require_additional, generated):
    manifest = exporter.read_json(run / "manifest.json")
    config = manifest.get("config", {}) if isinstance(manifest, dict) else {}
    api = config.get("api", {}) if isinstance(config, dict) else {}
    versions = config.get("control_versions", {}) if isinstance(config, dict) else {}
    model = api.get("model") or "未记录"
    judge = api.get("judge_model") or "未记录"
    bundle = config.get("bundle_schema_version", "未记录")
    filter_text = ("四阶段完整（额外信息也需通过）" if require_additional
                   else "元数据、粗块、原子命题均已通过")
    lines = [
        "# 提交包（submission）",
        "",
        "本目录由 `collect_submission.py` 自动生成，收集一次标注运行的各阶段产物，"
        "并附带一个可离线查看的展示页面。",
        "",
        "## 基本信息",
        "",
        f"- 生成时间：{generated}",
        f"- 收集来源：`{run.relative_to(PROJECT).as_posix()}`",
        f"- 标注模型：{model}；质检模型：{judge}",
        f"- 控制版本：Prompt {versions.get('prompts', '未记录')}；量表 {versions.get('scoring', '未记录')}；"
        f"领域分类 {versions.get('taxonomy', '未记录')}；冻结 Prompt 包 {bundle}",
        f"- 筛选条件：{filter_text}",
        f"- 样本：完成 {completed} / 总数 {total}",
        "",
        "## 文件说明",
        "",
        "| 文件 | 内容 |",
        "| --- | --- |",
        "| `metadata.jsonl` | 图片语言、目标领域和整图中文摘要 `summary` |",
        "| `macro_blocks.jsonl` | 双语粗块：`src` 原文、`tgt` 中文、`ps` 中文视觉描述 |",
        "| `propositions.jsonl` | 原子命题：`src` 原文摘录、`tgt` 中文、`interp_score` 1–5、`tags` 红线标签；"
        "不再包含 `summary_required` |",
        "| `additional_info.jsonl` | 面向解读和问答的图外补充 |",
        "| `manifest.json` | 运行清单：样本 ID、图片指纹与配置指纹 |",
        "| `summary.json` | 各阶段通过、失败、阻塞等统计 |",
        f"| `{REPORT_NAME}` | 展示页面：内嵌上述阶段产物文本，图片按相对路径加载 |",
        f"| `{README_NAME}` | 本说明 |",
        "",
        "## 查看展示页面",
        "",
        f"`{REPORT_NAME}` 不内嵌图片，图片通过相对路径加载（形如 `../image/<数据集>/<文件>`）。"
        "请保持 `submission/` 与图片目录的相对位置不变；把页面复制到其他位置时需同时调整图片路径。",
        "",
        "## 重新生成",
        "",
        "```bash",
        "python collect_submission.py",
        "python collect_submission.py --run output/<运行名>/production",
        "python collect_submission.py --require-additional",
        "```",
        "",
    ]
    if missing:
        lines += ["## 缺失文件", "", *[f"- `{name}` 未在来源目录中找到，未复制" for name in missing], ""]
    if not copied:
        lines += ["## 提示", "", "本次没有复制任何文件。", ""]
    return "\n".join(lines)


def collect(config="configs/settings.json", *, run=None, destination=DESTINATION, require_additional=False):
    settings = load_settings(config)
    source = resolve_run(settings, run)
    if not source.is_dir():
        raise ValueError(f"运行目录不存在：{source}")
    missing_required = [name for name in REQUIRED if not (source / name).is_file()]
    if missing_required:
        raise ValueError("来源目录缺少必要产物：" + "、".join(missing_required))
    target = project_path(destination)
    target.mkdir(parents=True, exist_ok=True)
    copied, missing = [], []
    for name in (*STAGE_FILES, "manifest.json", "summary.json"):
        origin = source / name
        if origin.is_file():
            copy_file(origin, target / name)
            copied.append(name)
        else:
            missing.append(name)
    images = project_path(settings["pipeline"]["image_dir"])
    html, completed, total, warnings = build_report(source, target, images, require_additional=require_additional)
    atomic_write(target / REPORT_NAME, html.encode("utf-8"))
    generated = datetime.now().astimezone().isoformat(timespec="seconds")
    readme = build_readme(run=source, settings=settings, copied=copied, missing=missing, completed=completed,
                         total=total, require_additional=require_additional, generated=generated)
    atomic_write(target / README_NAME, readme.encode("utf-8"))
    return {"source": source, "destination": target, "copied": copied, "missing": missing,
            "completed": completed, "total": total, "warnings": warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description="收集已有阶段产物到 submission 提交包")
    parser.add_argument("--config", default="configs/settings.json", help="项目内配置路径")
    parser.add_argument("--run", help="来源运行目录，默认使用本次运行目录（优先 production）")
    parser.add_argument("--dest", default=DESTINATION, help="目标目录，默认与 output 并列的 submission")
    parser.add_argument("--require-additional", action="store_true", help="要求额外信息阶段也通过")
    args = parser.parse_args(argv)
    try:
        result = collect(args.config, run=args.run, destination=args.dest,
                         require_additional=args.require_additional)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"收集失败：{exc}", file=sys.stderr)
        return 1
    print(f"收集来源：{result['source'].relative_to(PROJECT).as_posix()}")
    print(f"目标目录：{result['destination'].relative_to(PROJECT).as_posix()}")
    print(f"已复制：{'、'.join(result['copied']) or '无'}")
    if result["missing"]:
        print(f"未找到：{'、'.join(result['missing'])}")
    print(f"展示页面：{REPORT_NAME}（完成 {result['completed']}/{result['total']}）")
    print(f"说明文件：{README_NAME}")
    for warning in result["warnings"][:5]:
        print(f"跳过暂不可读或格式异常的检查点：{warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
