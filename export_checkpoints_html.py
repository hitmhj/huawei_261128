#!/usr/bin/env python3
"""Export completed annotation checkpoints into a text-only-data HTML report."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import time
from urllib.parse import quote


PROJECT = Path(__file__).resolve().parent
STAGES = ("metadata", "macro_blocks", "propositions", "additional_info")


def project_path(value):
    # Keep the intended directory layout, including an image-root symlink's name.
    path = Path(os.path.abspath(PROJECT / Path(value).expanduser()))
    try:
        path.relative_to(PROJECT)
    except ValueError:
        raise ValueError("路径必须位于脚本所在的项目目录内") from None
    return path


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def fingerprint(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def valid_checkpoint(checkpoint, stage, sid, previous, manifest):
    if not isinstance(checkpoint, dict):
        return False
    records = checkpoint.get("records")
    if (checkpoint.get("status") != "accepted" or checkpoint.get("stage") != stage
            or checkpoint.get("sample_id") != sid or not isinstance(records, list)
            or not all(isinstance(row, dict) and row.get("sample_id") == sid for row in records)):
        return False
    if stage != "additional_info" and not records:
        return False
    if previous:
        first = previous["metadata"]
        if (checkpoint.get("image_stamp") != first.get("image_stamp")
                or checkpoint.get("run_version") != first.get("run_version")):
            return False
    if manifest is not None:
        if (sid not in manifest.get("sample_ids", [])
                or checkpoint.get("run_version") != manifest.get("run_version")
                or checkpoint.get("image_stamp") != manifest.get("image_stamps", {}).get(sid)):
            return False
        upstream = {name: previous[name]["records"] for name in STAGES[:STAGES.index(stage)]}
        expected = fingerprint({"run_version": manifest["run_version"], "stage": stage,
                                "config": manifest["config"], "upstream": upstream})
        if checkpoint.get("context") != expected:
            return False
    return True


def collect(run, require_additional):
    manifest_path = run / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    if manifest is not None and not isinstance(manifest, dict):
        raise ValueError("manifest.json 格式无效")
    directory = run / "checkpoints" / "propositions"
    candidates = []
    if directory.exists():
        with os.scandir(directory) as entries:
            candidates = sorted(Path(entry.path) for entry in entries
                                if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False))
    samples, warnings = {}, []
    for path in candidates:
        try:
            candidate = read_json(path)
            sid = candidate.get("sample_id") if isinstance(candidate, dict) else None
            if not isinstance(sid, str) or not sid:
                continue
            relative = PurePosixPath(sid)
            if relative.is_absolute() or ".." in relative.parts or "\\" in sid:
                continue
            accepted = {}
            for stage in STAGES:
                checkpoint_path = run / "checkpoints" / stage / path.name
                try:
                    checkpoint = candidate if stage == "propositions" else read_json(checkpoint_path)
                except FileNotFoundError:
                    break
                if not valid_checkpoint(checkpoint, stage, sid, accepted, manifest):
                    break
                accepted[stage] = checkpoint
            required = STAGES if require_additional else STAGES[:3]
            if all(stage in accepted for stage in required):
                samples[sid] = {"records": {stage: accepted[stage]["records"] if stage in accepted else []
                                           for stage in STAGES},
                                "additional_complete": "additional_info" in accepted}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            warnings.append(f"{path.name}: {type(exc).__name__}: {exc}")
    total = len(manifest.get("sample_ids", [])) if manifest else len(candidates)
    api = manifest.get("config", {}).get("api", {}) if manifest else {}
    return dict(sorted(samples.items())), total, api, warnings


def export(run, images, output, require_additional):
    samples, total, api, warnings = collect(run, require_additional)
    for sid, sample in samples.items():
        image = images.joinpath(*PurePosixPath(sid).parts)
        sample["image"] = quote(os.path.relpath(image, output.parent).replace(os.sep, "/"), safe="/")
    data = {"samples": samples, "total": total, "api": api,
            "required_stages": 4 if require_additional else 3,
            "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
            "run": run.relative_to(PROJECT).as_posix(), "warnings": len(warnings)}
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = TEMPLATE.replace("__DATA__", encoded)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=output.parent,
                                         prefix=output.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(html)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    print(f"[{data['generated']}] 已导出 {len(samples)}/{total} 张完整条目 → {output}", flush=True)
    for warning in warnings[:5]:
        print(f"跳过暂不可读或格式异常的检查点：{warning}", file=sys.stderr)
    if not samples:
        print("当前尚无符合阶段完整条件的条目，可稍后再运行或使用 --watch 15。", flush=True)
    return len(samples)


def main(argv=None):
    parser = argparse.ArgumentParser(description="从正在运行的标注检查点导出 HTML 展示，图片使用相对路径")
    parser.add_argument("--run", required=True, help="项目内已有结果目录，例如 output/demo/evolve_01/round_01")
    parser.add_argument("--images", required=True, help="项目内图片根目录，例如 image/261202")
    parser.add_argument("--output", default="checkpoint_preview.html", help="输出 HTML 或 TXT，默认位于项目根目录")
    parser.add_argument("--require-additional", action="store_true", help="要求额外信息阶段也通过，筛选四阶段完整条目")
    parser.add_argument("--watch", type=float, default=0, metavar="SECONDS", help="定时更新报告，例如 --watch 15")
    args = parser.parse_args(argv)
    try:
        run, images, output = (project_path(value) for value in (args.run, args.images, args.output))
        if not run.is_dir() or not (run / "checkpoints").is_dir():
            raise ValueError("结果目录不存在或尚未生成 checkpoints，请核对当前运行日志中的输出目录")
        if output.suffix.lower() not in {".html", ".htm", ".txt"}:
            raise ValueError("输出文件扩展名应为 .html、.htm 或 .txt")
        try:
            output.resolve().relative_to((run / "checkpoints").resolve())
        except ValueError:
            pass
        else:
            raise ValueError("请将展示报告保存在 checkpoints 目录之外")
        if not 0 <= args.watch < float("inf") or (args.watch and args.watch < 1):
            raise ValueError("--watch 应为 0 或至少 1 秒")
        print(f"结果目录：{run.relative_to(PROJECT)}\n图片目录：{images.relative_to(PROJECT)}")
        print("筛选条件：四阶段完整" if args.require_additional else "筛选条件：元数据、粗块、原子命题均通过")
        while True:
            export(run, images, output, args.require_additional)
            if not args.watch:
                return 0
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\n已停止定时导出，最后一次生成的报告已保留。")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"导出失败：{exc}", file=sys.stderr)
        return 1


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>标注阶段展示</title>
<style>
:root {
  font-family: system-ui, "Microsoft YaHei", sans-serif;
  color: #20312b;
  background: #f3f5f3;
}
* { box-sizing: border-box; }
body { margin: 0; }
header {
  padding: 18px 24px;
  background: white;
  border-bottom: 1px solid #dbe2dd;
  display: flex;
  gap: 18px;
  align-items: center;
  justify-content: space-between;
}
h1 { font-size: 20px; margin: 0; }
#status { font-size: 13px; color: #66756d; margin-top: 5px; }
button, input { font: inherit; }
button, a { cursor: pointer; }
button {
  border: 1px solid #cbd6ce;
  background: white;
  border-radius: 5px;
  padding: 7px 11px;
  color: inherit;
}
button.active { background: #e4efe8; border-color: #83ab92; }
main { display: grid; grid-template-columns: 250px minmax(0, 1fr); min-height: 85vh; }
aside { border-right: 1px solid #dbe2dd; padding: 14px; }
#search { width: 100%; padding: 9px; border: 1px solid #cbd6ce; border-radius: 5px; }
#list button {
  display: block;
  width: 100%;
  text-align: left;
  margin-top: 7px;
  overflow-wrap: anywhere;
  font-size: 13px;
}
.work {
  padding: 18px;
  display: grid;
  grid-template-columns: minmax(280px, .9fr) minmax(350px, 1.1fr);
  gap: 18px;
  min-width: 0;
}
.pane { background: white; border: 1px solid #dbe2dd; border-radius: 7px; padding: 16px; min-width: 0; }
.picture { align-self: start; position: sticky; top: 14px; }
.path { font-size: 12px; color: #66756d; overflow-wrap: anywhere; }
#image { margin-top: 12px; min-height: 240px; display: grid; place-items: center; }
#image img { max-width: 100%; max-height: 75vh; object-fit: contain; }
#tabs { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 14px; }
.card { border: 1px solid #e0e6e1; border-radius: 6px; padding: 12px; margin-bottom: 12px; }
.card h3 { font-size: 14px; margin: 0 0 8px; color: #286340; }
.text {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  padding: 9px;
  background: #f1f4f1;
  border-radius: 4px;
  margin: 7px 0;
}
.label { font-size: 12px; color: #66756d; }
.score { margin-top: 8px; color: #375d47; font-size: 13px; }
.error { color: #985b24; font-size: 13px; overflow-wrap: anywhere; }
.empty { color: #66756d; padding: 20px 0; }
a { color: #286340; }
#model { margin: 0 0 12px; font-size: 12px; color: #66756d; }
@media (max-width: 1050px) {
  .work { grid-template-columns: 1fr; }
  .picture { position: static; }
}
@media (max-width: 680px) {
  main { display: block; }
  aside { border-right: 0; border-bottom: 1px solid #dbe2dd; }
  .work { padding: 10px; }
  header { padding: 14px; align-items: flex-start; }
  #list { max-height: 180px; overflow: auto; }
}
</style>
</head>
<body>
<header>
  <div><h1>标注阶段展示</h1><div id="status"></div></div>
  <button id="reload">刷新报告</button>
</header>
<main>
  <aside><input id="search" placeholder="搜索图片路径"><nav id="list"></nav></aside>
  <section class="work">
    <article class="pane picture">
      <div class="path" id="path"></div>
      <p><a id="open" target="_blank" rel="noopener">打开原图</a></p>
      <div id="image"></div>
    </article>
    <article class="pane">
      <div id="model"></div>
      <div id="tabs"></div>
      <div id="content"></div>
    </article>
  </section>
</main>
<script id="export-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('export-data').textContent);
const ids = Object.keys(DATA.samples);
const names = {
  metadata: '元数据',
  macro_blocks: '粗块',
  propositions: '原子命题',
  additional_info: '额外信息'
};
let current = ids[0] || null;
let stage = 'propositions';

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

document.getElementById('status').textContent =
  `${DATA.required_stages} 阶段完整 ${ids.length}/${DATA.total} 张 · ${DATA.run} · ${DATA.generated}`;
document.getElementById('model').textContent = DATA.api.model ? `标注模型 ${DATA.api.model}` : '';

function renderList() {
  const root = document.getElementById('list');
  const query = document.getElementById('search').value.toLowerCase();
  root.replaceChildren();
  for (const sid of ids.filter(value => value.toLowerCase().includes(query))) {
    const button = el('button', sid === current ? 'active' : '', sid);
    button.onclick = () => {
      current = sid;
      render(true);
    };
    root.append(button);
  }
}

function addText(card, label, value) {
  card.append(el('div', 'label', label), el('div', 'text', value || '—'));
}

function renderImage() {
  const box = document.getElementById('image');
  const link = document.getElementById('open');
  box.replaceChildren();
  document.getElementById('path').textContent = current || '';
  if (!current) {
    link.removeAttribute('href');
    return;
  }
  const sid = current;
  const src = DATA.samples[sid].image;
  link.href = src;
  const image = new Image();
  image.alt = sid;
  image.decoding = 'async';
  image.loading = 'lazy';
  image.onerror = () => {
    if (current !== sid) return;
    box.replaceChildren(
      el('div', 'error', '图片加载失败。请在本机确认图片文件存在，并让报告与 image 目录保持导出时的相对位置。'),
      el('div', 'path', src)
    );
  };
  image.src = src;
  box.append(image);
}

function renderCard(row) {
  const card = el('section', 'card');
  if (stage === 'metadata') {
    card.append(el('h3', '', '图片元数据'));
    addText(card, '源语言 → 目标语言', `${(row.lang.src || []).join(', ')} → ${row.lang.tgt}`);
    addText(card, '领域', row.domain);
    return card;
  }
  if (stage === 'additional_info') {
    card.append(el('h3', '', `${row.add_id} · ${row.macro_id} · ${row.pros_id || '全图/跨命题'}`));
    addText(card, '补充信息', row.output);
    return card;
  }
  const title = stage === 'propositions' ? `${row.pros_id} · ${row.macro_id}` : row.macro_id;
  card.append(el('h3', '', title));
  if (row.src) {
    addText(card, '原文', row.src);
    addText(card, '中文', row.tgt);
  } else if (stage === 'propositions') {
    addText(card, '视觉事实', row.tgt);
  }
  if (row.ps) addText(card, '视觉描述', row.ps);
  if (stage === 'propositions') {
    card.append(el('div', 'score', `${row.summary_required ? '摘要必保' : '摘要可选'} · 重要度 ${row.interp_score}/5`));
    if (row.tags && row.tags.length) card.append(el('div', 'score', row.tags.join(' · ')));
  }
  return card;
}

function render(changeImage) {
  renderList();
  if (changeImage) renderImage();
  const tabs = document.getElementById('tabs');
  const content = document.getElementById('content');
  tabs.replaceChildren();
  content.replaceChildren();
  if (!current) {
    content.append(el('div', 'empty', '当前尚无符合条件的条目。已有报告更新后可点击“刷新报告”。'));
    return;
  }
  const sample = DATA.samples[current];
  for (const key of Object.keys(names)) {
    const button = el('button', stage === key ? 'active' : '', `${names[key]} (${sample.records[key].length})`);
    button.onclick = () => {
      stage = key;
      render(false);
    };
    tabs.append(button);
  }
  const rows = sample.records[stage];
  if (!rows.length) {
    let message = '该阶段暂无记录。';
    if (stage === 'additional_info') {
      message = sample.additional_complete ? '已完成，该图片暂无额外信息。' : '额外信息阶段尚未完成。';
    }
    content.append(el('div', 'empty', message));
    return;
  }
  for (const row of rows) content.append(renderCard(row));
}

document.getElementById('search').oninput = renderList;
document.getElementById('reload').onclick = () => location.reload();
render(true);
</script>
</body>
</html>'''


if __name__ == "__main__":
    raise SystemExit(main())
