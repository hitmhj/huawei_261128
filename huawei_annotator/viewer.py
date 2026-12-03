"""Build a self-contained HTML review page for one annotation run."""
import json
import os
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .checkpoints import write_json
from .schema import STAGES, Invalid, parse_json, require

STAGE_LABELS = {
    "metadata": "元数据",
    "macro_blocks": "粗块",
    "propositions": "原子命题",
    "additional_info": "额外信息",
}
STAGE_PROMPTS = {
    "metadata": ("metadata",),
    "macro_blocks": ("macro_blocks", "macro_review", "transcription_review", "macro_repair"),
    "propositions": ("propositions", "coverage"),
    "additional_info": ("additional_info",),
}


def make_context(prompts, api):
    model = api.get("model")
    judge = api.get("judge_model")
    stages = {}
    for stage in STAGES:
        used_models = [model]
        if stage in {"macro_blocks", "propositions"} and judge != model:
            used_models.append(judge)
        stages[stage] = {
            "label": STAGE_LABELS[stage],
            "annotation_model": model,
            "judge_model": judge if stage in {"macro_blocks", "propositions"} else None,
            "prompts": [{"name": name, "text": prompts[name]} for name in STAGE_PROMPTS[stage]],
        }
    return {"version": 1, "stages": stages,
            "api": {"provider": "hm_aigc", "model": model,
                    "judge_model": judge, "model_agent": api.get("model_agent")}}


def _read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                rows.append(parse_json(line))
            except Invalid as exc:
                raise Invalid(exc.code, f"{path.name}:{number}: {exc}") from exc
    return rows


def _image_source(image_path, output):
    relative = os.path.relpath(image_path, output)
    return quote(relative.replace(os.sep, "/"), safe="/")


def build_viewer(output, *, image_root, context):
    output = Path(output)
    image_root = Path(image_root)
    manifest_path = output / "manifest.json"
    require(manifest_path.is_file(), "viewer", "run has no manifest.json")
    manifest = parse_json(manifest_path.read_text(encoding="utf-8"))
    require(isinstance(manifest.get("sample_ids"), list), "viewer", "manifest has no sample_ids")
    sample_ids = manifest["sample_ids"]
    require(len(sample_ids) == len(set(sample_ids)), "viewer", "manifest sample_ids are not unique")
    records = {sid: {stage: [] for stage in STAGES} for sid in sample_ids}
    for stage in STAGES:
        for row in _read_jsonl(output / f"{stage}.jsonl"):
            sid = row.get("sample_id")
            if sid in records:
                records[sid][stage].append(row)
    images, missing = {}, []
    for sid in sample_ids:
        relative = PurePosixPath(sid)
        require(not relative.is_absolute() and ".." not in relative.parts,
                "viewer", "unsafe sample path in manifest")
        image_path = image_root.joinpath(*relative.parts)
        images[sid] = _image_source(image_path, output)
        if not image_path.is_file():
            missing.append(sid)
    data = {
        "sample_ids": sample_ids,
        "images": images,
        "missing_images": missing,
        "records": records,
        "stages": context["stages"],
        "api": context["api"],
        "stage_order": list(STAGES),
    }
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    html = _TEMPLATE.replace("__VIEWER_DATA__", encoded)
    path = output / "viewer.html"
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(html)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    write_json(output / "viewer_manifest.json", {
        "version": 1, "html": "viewer.html", "samples": len(sample_ids),
        "missing_images": missing,
    })
    return path


_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>图片标注审阅</title>
<style>
:root {
  --bg: #f3f5f2;
  --surface: #ffffff;
  --surface-2: #eef1ed;
  --ink: #1d2521;
  --muted: #68736d;
  --line: #d8ded9;
  --accent: #205f8b;
  --accent-soft: #e7f0f6;
  --warn: #9a5a19;
  --warn-soft: #fbefd9;
  --ok: #2f6c4f;
  --ok-soft: #e8f2ec;
}
* { box-sizing: border-box; }
html, body { margin: 0; min-height: 100%; }
body {
  background: var(--bg);
  color: var(--ink);
  font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans CJK SC", sans-serif;
}
button, input { font: inherit; }
header {
  min-height: 68px;
  padding: 14px 22px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  background: var(--surface);
  border-bottom: 1px solid var(--line);
}
header h1 { margin: 0; font-size: 18px; letter-spacing: 0; }
header p { margin: 2px 0 0; color: var(--muted); font-size: 12px; }
#search {
  width: min(340px, 45vw);
  padding: 8px 10px;
  border: 1px solid var(--line);
  border-radius: 6px;
  background: var(--bg);
  color: var(--ink);
}
main {
  display: grid;
  grid-template-columns: 260px minmax(0, 1fr);
  min-height: calc(100vh - 68px);
}
aside {
  border-right: 1px solid var(--line);
  background: var(--surface-2);
  min-width: 0;
}
.side-label {
  padding: 12px 14px 8px;
  color: var(--muted);
  font-size: 12px;
  font-weight: 600;
}
#samples { padding: 0 8px 18px; }
.sample {
  display: block;
  width: 100%;
  margin: 2px 0;
  padding: 8px 9px;
  border: 0;
  border-radius: 5px;
  background: transparent;
  color: var(--ink);
  text-align: left;
  cursor: pointer;
  overflow-wrap: anywhere;
}
.sample:hover { background: #e2e7e2; }
.sample.active { background: var(--accent-soft); color: var(--accent); }
.sample small { display: block; color: var(--muted); font-size: 11px; }
.workspace {
  display: grid;
  grid-template-columns: minmax(320px, 0.9fr) minmax(360px, 1.1fr);
  gap: 16px;
  padding: 16px;
  min-width: 0;
}
.pane {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 7px;
  min-width: 0;
}
.image-pane { align-self: start; position: sticky; top: 16px; }
.pane-head {
  min-height: 48px;
  padding: 10px 12px;
  border-bottom: 1px solid var(--line);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.path { color: var(--muted); font-size: 12px; overflow-wrap: anywhere; }
.open-link { color: var(--accent); text-decoration: none; white-space: nowrap; }
.image-frame {
  min-height: 320px;
  max-height: calc(100vh - 150px);
  padding: 12px;
  display: grid;
  place-items: center;
  background: #f7f8f6;
  overflow: auto;
}
.image-frame img { max-width: 100%; max-height: calc(100vh - 180px); object-fit: contain; }
.image-error { color: var(--warn); padding: 20px; text-align: center; }
.annotation-pane { min-height: 500px; }
.stage-tabs { display: flex; gap: 4px; flex-wrap: wrap; }
.stage-tab {
  border: 1px solid transparent;
  border-radius: 5px;
  background: transparent;
  color: var(--muted);
  padding: 5px 8px;
  cursor: pointer;
}
.stage-tab:hover { background: var(--surface-2); }
.stage-tab.active { border-color: #bed2df; background: var(--accent-soft); color: var(--accent); }
.stage-tab b { font-weight: 600; }
.count { margin-left: 4px; font-size: 11px; }
.model-line { margin: 0; padding: 9px 12px; border-bottom: 1px solid var(--line); color: var(--muted); font-size: 12px; }
.model-line strong { color: var(--ink); font-weight: 600; }
#annotations { padding: 12px; }
.empty { color: var(--muted); padding: 22px 8px; text-align: center; }
.field-grid { display: grid; grid-template-columns: 110px minmax(0, 1fr); gap: 8px 12px; margin: 4px 0; }
.field-grid dt { color: var(--muted); }
.field-grid dd { margin: 0; overflow-wrap: anywhere; }
.macro {
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 12px;
  margin-bottom: 10px;
}
.macro:last-child { margin-bottom: 0; }
.macro header { min-height: 0; padding: 0 0 8px; border: 0; display: flex; justify-content: space-between; gap: 8px; background: transparent; }
.macro-id { font-weight: 700; color: var(--accent); }
.text-pair { display: grid; gap: 7px; }
.text-block { padding: 8px 10px; background: var(--surface-2); border-radius: 5px; white-space: pre-wrap; overflow-wrap: anywhere; }
.text-block label { display: block; color: var(--muted); font-size: 11px; margin-bottom: 2px; }
.labels { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.label { padding: 2px 6px; border-radius: 999px; font-size: 11px; background: var(--accent-soft); color: var(--accent); }
.label.strict { background: var(--warn-soft); color: var(--warn); }
.label.required { background: var(--ok-soft); color: var(--ok); }
.score { min-width: 56px; text-align: center; padding: 2px 7px; border-radius: 5px; background: var(--accent-soft); color: var(--accent); font-weight: 700; white-space: nowrap; }
.prompt-panel { border-top: 1px solid var(--line); padding: 10px 12px 14px; }
.prompt-panel summary { cursor: pointer; color: var(--accent); font-weight: 600; }
.prompt-item { margin-top: 10px; }
.prompt-item h3 { margin: 0 0 5px; font-size: 12px; color: var(--muted); font-weight: 600; }
.prompt-item pre { margin: 0; padding: 10px; max-height: 260px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere; background: var(--surface-2); border-radius: 5px; font: 12px/1.5 ui-monospace, SFMono-Regular, Consolas, monospace; }
@media (max-width: 1050px) {
  .workspace { grid-template-columns: 1fr; }
  .image-pane { position: static; }
  .image-frame { min-height: 240px; }
}
@media (max-width: 760px) {
  header { align-items: flex-start; flex-direction: column; }
  #search { width: 100%; }
  main { display: block; }
  aside { border-right: 0; border-bottom: 1px solid var(--line); }
  #samples { display: flex; overflow-x: auto; padding-bottom: 10px; }
  .sample { min-width: 190px; }
  .workspace { padding: 10px; }
  .field-grid { grid-template-columns: 82px minmax(0, 1fr); }
}
</style>
</head>
<body>
<header>
  <div><h1>图片标注审阅</h1><p id="summary"></p></div>
  <input id="search" type="search" placeholder="筛选样本路径">
</header>
<main>
  <aside><div class="side-label">样本</div><nav id="samples"></nav></aside>
  <section class="workspace">
    <article class="pane image-pane">
      <div class="pane-head"><span class="path" id="sample-path"></span><a class="open-link" id="open-image" target="_blank" rel="noopener">打开原图</a></div>
      <div class="image-frame" id="image-frame"></div>
    </article>
    <article class="pane annotation-pane">
      <div class="pane-head"><div class="stage-tabs" id="stage-tabs"></div></div>
      <p class="model-line" id="model-line"></p>
      <div id="annotations"></div>
      <details class="prompt-panel"><summary>标注与质检提示词</summary><div id="prompts"></div></details>
    </article>
  </section>
</main>
<script id="viewer-data" type="application/json">__VIEWER_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('viewer-data').textContent);
const LABELS = {metadata:'元数据',macro_blocks:'粗块',propositions:'原子命题',additional_info:'额外信息'};
let activeSample = DATA.sample_ids[0] || null;
let activeStage = 'metadata';
let filter = '';

function make(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function rows(stage) { return activeSample ? DATA.records[activeSample][stage] : []; }
function hasRows(sample) { return DATA.stage_order.some(stage => DATA.records[sample][stage].length); }
function chooseStage(sample) {
  for (const stage of ['propositions','macro_blocks','metadata','additional_info']) {
    if (DATA.records[sample][stage].length) return stage;
  }
  return 'metadata';
}
function renderHeader() {
  const totalProps = Object.values(DATA.records).reduce((n, sample) => n + sample.propositions.length, 0);
  document.getElementById('summary').textContent = `${DATA.sample_ids.length} 个样本 · ${totalProps} 条原子命题` + (DATA.missing_images.length ? ` · ${DATA.missing_images.length} 张图片缺失` : '');
}
function renderSamples() {
  const nav = document.getElementById('samples');
  nav.replaceChildren();
  const visible = DATA.sample_ids.filter(sid => sid.toLowerCase().includes(filter));
  if (!visible.length) { nav.append(make('div','empty','没有匹配的样本')); return; }
  for (const sid of visible) {
    const button = make('button','sample' + (sid === activeSample ? ' active' : ''));
    button.type = 'button';
    button.append(make('span','',sid));
    const count = DATA.stage_order.reduce((n, stage) => n + DATA.records[sid][stage].length, 0);
    button.append(make('small','',`${count} 条记录`));
    button.addEventListener('click', () => { activeSample = sid; activeStage = chooseStage(sid); render(); });
    nav.append(button);
  }
}
function renderStageTabs() {
  const tabs = document.getElementById('stage-tabs');
  tabs.replaceChildren();
  for (const stage of DATA.stage_order) {
    const button = make('button','stage-tab' + (stage === activeStage ? ' active' : ''));
    button.type = 'button';
    const name = make('b','',LABELS[stage]);
    button.append(name, make('span','count',String(rows(stage).length)));
    button.addEventListener('click', () => { activeStage = stage; render(); });
    tabs.append(button);
  }
}
function textBlock(label, text) {
  const node = make('div','text-block');
  node.append(make('label','',label), document.createTextNode(text || '—'));
  return node;
}
function macroCard(row, proposition) {
  const card = make('section','macro');
  const head = make('header');
  head.append(make('span','macro-id',row.macro_id));
  if (proposition) head.append(make('span','score',`重要度 ${proposition.interp_score}`));
  card.append(head);
  const pair = make('div','text-pair');
  if (row.src) {
    pair.append(textBlock('原文',row.src), textBlock('译文',row.tgt));
  } else if (proposition) {
    pair.append(textBlock('视觉事实',row.tgt));
  }
  if (row.ps) pair.append(textBlock('视觉描述',row.ps));
  card.append(pair);
  if (proposition) {
    const labels = make('div','labels');
    labels.append(make('span','label ' + (proposition.summary_required ? 'required' : ''), proposition.summary_required ? '摘要必保' : '摘要可选'));
    for (const tag of proposition.tags || []) labels.append(make('span','label strict',tag));
    card.append(labels);
  }
  return card;
}
function renderMetadata(list) {
  const row = list[0];
  if (!row) return make('div','empty','该阶段无记录');
  const dl = make('dl','field-grid');
  const add = (key, value) => { dl.append(make('dt','',key), make('dd','',value)); };
  add('语言', `${row.lang.src.join(', ')} → ${row.lang.tgt}`);
  add('领域', row.domain);
  return dl;
}
function renderMacro(list) {
  const box = document.createDocumentFragment();
  for (const row of list) box.append(macroCard(row));
  return box;
}
function renderPropositions(list) {
  if (!list.length) return make('div','empty','该阶段无记录');
  const byMacro = new Map();
  for (const row of list) {
    if (!byMacro.has(row.macro_id)) byMacro.set(row.macro_id, []);
    byMacro.get(row.macro_id).push(row);
  }
  const box = document.createDocumentFragment();
  for (const [mid, props] of byMacro) {
    for (const prop of props) {
      const row = {macro_id: mid, src: prop.src, tgt: prop.tgt, ps: ''};
      box.append(macroCard(row, prop));
    }
  }
  return box;
}
function renderAdditional(list) {
  if (!list.length) return make('div','empty','该阶段无记录');
  const box = document.createDocumentFragment();
  for (const row of list) {
    const card = make('section','macro');
    const head = make('header');
    head.append(make('span','macro-id',`${row.add_id} · ${row.macro_id}`), make('span','path',row.pros_id || '全图/跨命题'));
    card.append(head, textBlock('补充内容', row.output));
    box.append(card);
  }
  return box;
}
function renderAnnotations() {
  const root = document.getElementById('annotations');
  const list = rows(activeStage);
  let content;
  if (activeStage === 'metadata') content = renderMetadata(list);
  else if (activeStage === 'macro_blocks') content = renderMacro(list);
  else if (activeStage === 'propositions') content = renderPropositions(list);
  else content = renderAdditional(list);
  root.replaceChildren(content);
}
function renderModelAndPrompts() {
  const info = DATA.stages[activeStage];
  const line = document.getElementById('model-line');
  line.replaceChildren(make('strong','','标注模型：'), document.createTextNode(info.annotation_model || '未记录'));
  if (info.judge_model) line.append(document.createTextNode(`　质检模型：`), make('strong','',info.judge_model));
  line.append(document.createTextNode(`　接口：${DATA.api.provider || '未记录'}`));
  const root = document.getElementById('prompts');
  root.replaceChildren();
  for (const item of info.prompts) {
    const section = make('section','prompt-item');
    section.append(make('h3','',item.name));
    const pre = make('pre','',item.text);
    section.append(pre);
    root.append(section);
  }
}
function renderImage() {
  const frame = document.getElementById('image-frame');
  frame.replaceChildren();
  document.getElementById('sample-path').textContent = activeSample || '';
  const link = document.getElementById('open-image');
  if (!activeSample) { link.removeAttribute('href'); return; }
  const src = DATA.images[activeSample];
  link.href = src;
  if (DATA.missing_images.includes(activeSample)) {
    frame.append(make('div','image-error','原图路径不可用。请保留运行目录与图片目录的相对位置，或用 viewer --images 重新指定图片根目录。'));
    return;
  }
  const img = new Image();
  img.alt = activeSample;
  img.loading = 'lazy';
  img.src = src;
  img.addEventListener('error', () => {
    frame.replaceChildren(make('div','image-error','浏览器无法读取原图。请确认 HTML 与图片目录的相对位置未改变。'));
  });
  frame.append(img);
}
function render() {
  renderSamples();
  renderStageTabs();
  renderImage();
  renderAnnotations();
  renderModelAndPrompts();
}
document.getElementById('search').addEventListener('input', event => {
  filter = event.target.value.trim().toLowerCase();
  renderSamples();
});
if (activeSample) activeStage = chooseStage(activeSample);
renderHeader();
render();
</script>
</body>
</html>'''
