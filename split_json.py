#!/usr/bin/env python3
"""Split submission JSONL files into nested JSON beside every source image."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path, PurePosixPath
import sys


MEDIA = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
STAGE_FILES = (
    "metadata.jsonl",
    "macro_blocks.jsonl",
    "propositions.jsonl",
    "additional_info.jsonl",
)
README_NAME = "README_annotation.md"


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{number} JSON 格式错误：{exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{number} 必须是 JSON 对象")
            rows.append(row)
    return rows


def resolve_submission(path):
    path = path.expanduser().resolve()
    if all((path / name).is_file() for name in STAGE_FILES):
        return path

    candidates = [
        child
        for child in path.iterdir()
        if child.is_dir()
        and all((child / name).is_file() for name in STAGE_FILES)
    ] if path.is_dir() else []
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError("submission 目录中没有找到四阶段 JSONL")

    candidates.sort(
        key=lambda child: max(
            (child / name).stat().st_mtime_ns
            for name in STAGE_FILES
        ),
        reverse=True,
    )
    print(f"发现多个 submission，使用最近更新的：{candidates[0]}")
    return candidates[0]


def build_image_index(image_root):
    index = {}
    for path in image_root.rglob("*"):
        if (
            not path.is_file()
            or path.is_symlink()
            or path.suffix.lower() not in MEDIA
        ):
            continue
        relative = path.relative_to(image_root).as_posix()
        index[relative] = path
        index[f"{image_root.name}/{relative}"] = path
    return index


def resolve_image(sample_id, image_root, index):
    if sample_id in index:
        return index[sample_id]

    parts = PurePosixPath(sample_id).parts
    if parts and parts[0] == image_root.name:
        stripped = PurePosixPath(*parts[1:]).as_posix()
        if stripped in index:
            return index[stripped]

    matches = {
        path
        for key, path in index.items()
        if key.endswith(sample_id) or sample_id.endswith(key)
    }
    if len(matches) == 1:
        return matches.pop()
    return None


def target_json(image_path):
    # ppt.jpg -> ppt.json; collisions are rejected before any file is written.
    return image_path.with_suffix(".json")


def group_by_sample(rows):
    grouped = defaultdict(list)
    for row in rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("阶段记录缺少有效 sample_id")
        grouped[sample_id].append(row)
    return grouped


def strip_fields(row, *fields):
    return {
        key: value
        for key, value in row.items()
        if key not in fields
    }


def build_image_json(sample_id, metadata, macros, propositions, extras):
    if len(metadata) != 1:
        raise ValueError(f"{sample_id} 的元数据记录数量不是 1")

    blocks = []
    by_macro = {}

    for macro in macros:
        block = {
            "src": macro["src"],
            "tgt": macro["tgt"],
            "ps": macro["ps"],
            "propositions": [],
            "additional_info": [],
        }
        blocks.append(block)
        by_macro[macro["macro_id"]] = block

    by_proposition = {}
    for proposition in propositions:
        macro_id = proposition["macro_id"]
        if macro_id not in by_macro:
            raise ValueError(f"{sample_id} 的命题引用了不存在的粗块 {macro_id}")
        item = {
            "src": proposition["src"],
            "tgt": proposition["tgt"],
            "interp_score": proposition["interp_score"],
            "tags": proposition["tags"],
            "additional_info": [],
        }
        by_macro[macro_id]["propositions"].append(item)
        by_proposition[proposition["pros_id"]] = (macro_id, item)

    whole_image_info = []
    for extra in extras:
        output = extra["output"]
        pros_id = extra.get("pros_id")
        if pros_id:
            if pros_id not in by_proposition:
                raise ValueError(f"{sample_id} 的额外信息引用了不存在的命题 {pros_id}")
            by_proposition[pros_id][1]["additional_info"].append(output)
        elif extra["macro_id"] in by_macro:
            by_macro[extra["macro_id"]]["additional_info"].append(output)
        else:
            whole_image_info.append(output)

    return {
        "metadata": strip_fields(metadata[0], "sample_id"),
        "macro_blocks": blocks,
        "additional_info": whole_image_info,
    }


def atomic_json(path, value, overwrite):
    if path.exists() and not overwrite:
        raise FileExistsError(f"文件已存在：{path}；需要覆盖请加 --overwrite")
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_readme(image_root, overwrite):
    path = image_root / README_NAME
    if path.exists() and not overwrite:
        return
    text = """# 单图标注 JSON

每张图片旁边有一个与图片主文件名相同的 JSON：

```text
ppt.jpg  -> ppt.json
新闻.png -> 新闻.json
```

JSON 结构：

```json
{
  "metadata": {
    "lang": {"src": ["ar"], "tgt": "zh"},
    "domain": "Document/News_Article",
    "summary": "整图中文摘要"
  },
  "macro_blocks": [
    {
      "src": "原文",
      "tgt": "中文",
      "ps": "视觉描述",
      "propositions": [
        {
          "src": "原文摘录",
          "tgt": "原子中文表达",
          "interp_score": 4,
          "tags": ["Strict_Num"],
          "additional_info": ["命题级补充"]
        }
      ],
      "additional_info": ["粗块级补充"]
    }
  ],
  "additional_info": ["整图级补充"]
}
```

`sample_id` 由 JSON 对应图片的相对路径确定。粗块和命题的父子关系通过嵌套数组表达，不保存内部 ID。空的额外信息使用空数组。

重新生成 JSONL 时，按图片路径生成 `sample_id`，按数组顺序生成 `M1/P1/A1` 等内部 ID。Prompt、量表和运行信息保存在 submission 目录，不重复写入每张图片。
"""
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description="把 submission 拆成每张图片旁的嵌套 JSON")
    parser.add_argument("--submission", required=True, help="submission 目录或其下某次运行目录")
    parser.add_argument("--image", required=True, help="图片根目录，例如 image/261202")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已经存在的 JSON")
    parser.add_argument("--no-readme", action="store_true", help="不生成 README_annotation.md")
    args = parser.parse_args(argv)

    try:
        submission = resolve_submission(Path(args.submission))
        image_root = Path(args.image).expanduser().resolve()
        if not image_root.is_dir():
            raise ValueError(f"图片目录不存在：{image_root}")

        tables = {
            name.removesuffix(".jsonl"): group_by_sample(
                read_jsonl(submission / name)
            )
            for name in STAGE_FILES
        }
        index = build_image_index(image_root)

        all_collisions = defaultdict(list)
        for image_path in set(index.values()):
            all_collisions[target_json(image_path)].append(image_path)
        conflict = {
            target: images
            for target, images in all_collisions.items()
            if len(images) > 1
        }
        if conflict:
            details = "\n".join(
                f"{target}: {', '.join(str(path) for path in images)}"
                for target, images in sorted(conflict.items())
            )
            raise ValueError(
                "图片目录中存在同名主文件，无法使用 ppt.json 命名：\n"
                + details
            )

        output = {}
        skipped = []

        for sample_id, metadata in tables["metadata"].items():
            macros = tables["macro_blocks"].get(sample_id, [])
            propositions = tables["propositions"].get(sample_id, [])
            extras = tables["additional_info"].get(sample_id, [])
            image_path = resolve_image(sample_id, image_root, index)
            if image_path is None:
                skipped.append((sample_id, "找不到对应图片"))
                continue
            if not macros:
                skipped.append((sample_id, "缺少粗块"))
                continue
            if not propositions:
                skipped.append((sample_id, "缺少原子命题"))
                continue

            value = build_image_json(
                sample_id,
                metadata,
                macros,
                propositions,
                extras,
            )
            target = target_json(image_path)
            output[target] = value

        if not args.no_readme:
            write_readme(image_root, args.overwrite)

        for path, value in sorted(output.items()):
            atomic_json(path, value, args.overwrite)

        print(f"submission：{submission}")
        print(f"图片目录：{image_root}")
        print(f"已生成单图 JSON：{len(output)} 个")
        print(f"跳过：{len(skipped)} 个")
        for sample_id, reason in skipped[:20]:
            print(f"  {sample_id}: {reason}")
        return 0 if not skipped else 2
    except (OSError, ValueError, KeyError, TypeError, FileExistsError) as exc:
        print(f"拆分失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
