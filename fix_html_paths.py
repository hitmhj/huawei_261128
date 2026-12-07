#!/usr/bin/env python3
"""Rewrite image paths in a checkpoint/viewer HTML to files beside the HTML."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from urllib.parse import quote


DATA_SCRIPT = re.compile(
    r"<script\b(?=[^>]*\bid\s*=\s*['\"](?P<id>viewer-data|export-data)['\"])[^>]*>"
    r"(?P<data>.*?)</script\s*>",
    re.IGNORECASE | re.DOTALL,
)


def find_html(directory):
    preferred = (
        directory / "checkpoint_preview.html",
        directory / "viewer.html",
    )
    for path in preferred:
        if path.is_file():
            return path
    matches = sorted(path for path in directory.glob("*.htm*") if path.is_file())
    if len(matches) == 1:
        return matches[0]
    raise ValueError("请使用 --html 指定要修复的 HTML 文件")


def relative_image(sample_id, html_path, images_root, strip_prefix):
    relative = PurePosixPath(sample_id)
    if relative.is_absolute() or ".." in relative.parts or "\\" in sample_id:
        raise ValueError(f"不安全的样本路径：{sample_id}")

    stripped = relative
    parts = list(relative.parts)
    if strip_prefix and parts and parts[0] == strip_prefix:
        stripped = PurePosixPath(*parts[1:])

    image_path = images_root.joinpath(*stripped.parts)
    relative_path = os.path.relpath(image_path, html_path.parent)
    encoded = quote(relative_path.replace(os.sep, "/"), safe="/")
    return encoded, image_path.is_file()


def fix_data(data, html_path, images_root, strip_prefix):
    changed = 0
    missing = []

    if "images" in data and isinstance(data["images"], dict):
        sample_ids = data.get("sample_ids", list(data["images"]))
        images = data["images"]
    elif isinstance(data.get("samples"), dict):
        sample_ids = list(data["samples"])
        images = None
    else:
        raise ValueError("HTML 中没有识别到图片数据")

    for sid in sample_ids:
        try:
            value, exists = relative_image(
                sid,
                html_path,
                images_root,
                strip_prefix,
            )
        except ValueError as exc:
            print(f"跳过：{exc}", file=sys.stderr)
            missing.append(str(sid))
            continue

        if images is not None:
            old = images.get(sid)
            images[sid] = value
        else:
            old = data["samples"][sid].get("image")
            data["samples"][sid]["image"] = value

        if old != value:
            changed += 1
        if not exists:
            missing.append(str(sid))

    if images is not None:
        data["missing_images"] = missing
    return changed, missing


def main(argv=None):
    parser = argparse.ArgumentParser(description="修复 HTML 中的图片相对路径")
    parser.add_argument(
        "--html",
        help="HTML 文件；默认自动查找 checkpoint_preview.html 或 viewer.html",
    )
    parser.add_argument(
        "--images",
        help="图片根目录；默认使用 HTML 所在目录",
    )
    parser.add_argument(
        "--strip-prefix",
        help="从样本 ID 开头删除的目录名；默认使用 HTML 所在目录的名称",
    )
    parser.add_argument(
        "--output",
        help="修复后的 HTML；默认生成 *_fixed.html",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="覆盖原 HTML，并保留 .bak 备份",
    )
    args = parser.parse_args(argv)

    try:
        html_path = (
            Path(args.html).expanduser().resolve()
            if args.html
            else find_html(Path.cwd())
        )
        if not html_path.is_file():
            raise ValueError(f"HTML 不存在：{html_path}")

        images_root = (
            Path(args.images).expanduser().resolve()
            if args.images
            else html_path.parent
        )
        if not images_root.is_dir():
            raise ValueError(f"图片根目录不存在：{images_root}")

        strip_prefix = (
            args.strip_prefix
            if args.strip_prefix is not None
            else html_path.parent.name
        )

        html = html_path.read_text(encoding="utf-8-sig")
        matches = list(DATA_SCRIPT.finditer(html))
        if len(matches) != 1:
            raise ValueError("未找到唯一的数据区，请确认这是本项目生成的 HTML")

        match = matches[0]
        data = json.loads(match.group("data"))
        changed, missing = fix_data(
            data,
            html_path,
            images_root,
            strip_prefix,
        )
        encoded = json.dumps(
            data,
            ensure_ascii=False,
            allow_nan=False,
        ).replace("<", "\\u003c")
        fixed = html[:match.start("data")] + encoded + html[match.end("data"):]

        if args.in_place:
            backup = html_path.with_name(html_path.name + ".bak")
            if not backup.exists():
                backup.write_bytes(html_path.read_bytes())
            output = html_path
        else:
            output = (
                Path(args.output).expanduser().resolve()
                if args.output
                else html_path.with_name(html_path.stem + "_fixed.html")
            )

        temporary = output.with_name(output.name + f".tmp.{os.getpid()}")
        try:
            temporary.write_text(fixed, encoding="utf-8", newline="\n")
            os.replace(temporary, output)
        finally:
            if temporary.exists():
                temporary.unlink()

        print(f"已修复：{output}")
        print(f"路径更新：{changed} 张")
        print(f"找不到图片：{len(missing)} 张")
        for sid in missing[:20]:
            print(f"  {sid}")
        print(
            "示例：261202/ar_demo_package/originals/ppt.jpg"
            " → ar_demo_package/originals/ppt.jpg"
        )
        return 0 if not missing else 2
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        print(f"修复失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
