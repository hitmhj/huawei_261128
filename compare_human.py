#!/usr/bin/env python3
"""Compare evaluate.py HTML with human ratings. Python 3.10+, standard library only.

    python compare_human.py --html image/261202/ours_evaluation.html --human-dir image/261202/human
    python compare_human.py --html ours_evaluation.html --human-dir . --output comparison.html

The default human directory is human/ beside the HTML, falling back to the HTML
directory itself. The source HTML, its JSON neighbors and images are read-only.
Compare the original R and R without visual propositions on the same images.
Both reuse the HTML's judgements. No model or SDK is used.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html.parser import HTMLParser
from itertools import combinations
import json
from math import fsum, isfinite, sqrt
import os
from pathlib import Path, PurePosixPath
import random
import re
import sys
from tempfile import NamedTemporaryFile
from unicodedata import normalize
from urllib.parse import quote

FIELDS = {"img_accuracy": "图像准确性", "completeness": "完整性", "inference": "推断",
          "structure": "结构", "language": "语言", "scene": "场景"}
MEDIA = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
WEIGHTS = {5: 16, 4: 8, 3: 4, 2: 2, 1: 1}
TASKS = {"r": "含视觉 R", "text": "不含视觉 R", "mos": "摘要评分"}


def normalized(value):
    return normalize("NFC", value.strip().replace("\\", "/")) if isinstance(value, str) else ""


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        result = float(value)
    except (ValueError, OverflowError):
        return None
    return result if isfinite(result) else None


def check_path(path):
    if (not path or ":" in path or "\\" in path or any(ord(c) < 32 for c in path)
            or any(p in ("", ".", "..") for p in path.split("/"))):
        raise ValueError("相对路径不合法")


class Node:
    """A small read-only representation of one case, not the surrounding page."""
    def __init__(self, tag, attrs):
        self.tag, self.attrs = tag, attrs
        self.classes = attrs.get("class", "").split()
        self.children = []

    def text(self):
        return "".join(c.text() if isinstance(c, Node) else c for c in self.children)

    def find(self, tag, cls=None):
        for child in self.children:
            if isinstance(child, Node):
                if child.tag == tag and (cls is None or cls in child.classes):
                    yield child
                yield from child.find(tag, cls)


class ReportReader(HTMLParser):
    """Read the two existing versions of evaluate.py, including nested details."""
    VOID = {"img", "br", "hr", "input", "meta", "source", "link", "wbr"}

    def __init__(self, issues):
        super().__init__(convert_charrefs=True)
        self.issues, self.stack, self.cases = issues, [], []

    def handle_starttag(self, tag, attrs):
        node = Node(tag, {k: v or "" for k, v in attrs})
        if tag == "details" and "case" in node.classes:
            self.discard_partial()
            self.stack.append(node)
        elif self.stack:
            self.stack[-1].children.append(node)
            if tag not in self.VOID:
                self.stack.append(node)

    def handle_data(self, data):
        if self.stack:
            self.stack[-1].children.append(data)

    def handle_endtag(self, tag):
        if not self.stack or tag != self.stack[-1].tag:
            return
        node = self.stack.pop()
        if not self.stack:
            key = node.attrs.get("data-key", "")
            try:
                self.cases.append(parse_case(node, key))
            except ValueError as exc:
                self.issues.append(("AI 格式", key, str(exc)))

    def discard_partial(self):
        if self.stack:
            self.issues.append(("AI 格式", self.stack[0].attrs.get("data-key", ""), "案例 HTML 不完整"))
            self.stack.clear()


def weighted_r(facts):
    """Rebuild the grade denominators and normalize over the remaining grades."""
    if not facts:
        return None, "无可计分命题"
    if any(f[1] == "评审异常" for f in facts):
        return None, "解读评审异常"
    if any(f[1] == "待核" for f in facts):
        return None, "解读有待核项或区间"
    groups = defaultdict(Counter)
    for title, state, *_ in facts:
        level = re.search(r"([1-5])\s*级$", title)
        if not level or state not in ("命中", "未命中"):
            return None, "命题判定不完整"
        groups[int(level[1])][state] += 1
    score = 100 * fsum(WEIGHTS[k] * c["命中"] / c.total() for k, c in groups.items())
    score /= sum(WEIGHTS[k] for k in groups)
    return round(score, 10), ""


def read_r(label, facts, expected=None):
    """Recover unrounded single-image R only when the visible report agrees."""
    pct = re.fullmatch(r"(\d+(?:\.\d+)?)%", label)
    if facts and expected is not None and len(facts) != expected:
        return None, "命题数量与报告不符"
    score, reason = weighted_r(facts) if facts else (None, "")
    if reason:
        return None, reason
    if label.count("%") > 1:
        return None, "解读有待核项或区间"
    if not pct or not 0 <= float(pct[1]) <= 100:
        return None, "无有效 R"
    visible = float(pct[1])
    if score is None:
        return visible, ""
    if abs(score - visible) > 0.005001:
        return None, "R 与报告中的逐项判定不符"
    return score, ""


def text_only_r(facts, sources):
    """Use only propositions with a known, nonempty transcription."""
    ids = [f[0].split(" · ")[0] for f in facts]
    if not sources or not facts:
        return None, "报告缺少完整金标或逐项判定"
    if len(ids) != len(set(ids)) or set(ids) != sources.keys():
        return None, "金标与逐项判定的命题编号无法一一对应"
    if any(f[6] is None for f in facts):
        return None, "金标命题缺少有效 src，无法区分视觉与文字"
    remaining = [f for f in facts if not f[6]]
    if not remaining:
        return None, "全部为视觉命题，移除后无可计分命题"
    return weighted_r(remaining)


def visual_context(node):
    """Only explicit empty proposition src denotes a visual fact in split_json."""
    sub = next(node.find("details", "sub"), None)
    if sub is None:
        return [], {}
    try:
        gold = json.loads(next((p.text() for p in sub.find("pre")), ""))
    except (ValueError, RecursionError):
        return [], {}
    descriptions, sources = [], {}
    blocks = gold.get("macro_blocks") if isinstance(gold, dict) else None
    for m, block in enumerate(blocks if isinstance(blocks, list) else [], 1):
        if not isinstance(block, dict):
            continue
        ps, props = block.get("ps"), block.get("propositions")
        if isinstance(ps, str) and ps.strip():
            descriptions.append(f"M{m}　{ps}")
        for p, prop in enumerate(props if isinstance(props, list) else [], 1):
            pid = f"M{m}.P{p}"
            src = prop.get("src") if isinstance(prop, dict) and prop.get("id", pid) == pid else None
            sources[pid] = (src == "") if isinstance(src, str) and (src == "" or src.strip()) else None
    return descriptions, sources


def parse_case(node, key):
    check_path(key)
    parts = key.split("/")
    if len(parts) < 3 or parts[1] != "originals" or PurePosixPath(key).suffix.lower() not in MEDIA:
        raise ValueError("缺少有效的包名或原图路径")
    pkg = parts[0]
    if node.attrs.get("data-pkg", pkg) != pkg:
        raise ValueError("data-pkg 与图片路径不符")
    header = next(node.find("summary"), None)
    if header is None:
        raise ValueError("缺少案例分数栏")
    badges = [s.text().strip() for s in header.find("span", "pill")]
    def get(prefix):
        return next((b[len(prefix):].strip() for b in badges if b.startswith(prefix)), "")

    mos_label, r_label = get("摘要 "), get("R ")
    mos = int(mos_label) if re.fullmatch("[1-5]", mos_label) else None
    mos_reason = "" if mos else f"摘要{mos_label or '无有效分数'}"
    pictures, sources = visual_context(node)
    facts = []
    for fact in node.find("div", "fact"):
        title = next((b.text() for b in fact.find("b")), "")
        pills = [p.text() for p in fact.find("span", "pill")]
        prop = next((p.text() for p in fact.find("p", "prose")), "")
        evidence = next((p.text() for p in fact.find("p", "hint") if "dir" not in p.attrs), "")
        excerpt = next((p.text() for p in fact.find("blockquote")), "")
        visual = sources.get(title.split(" · ")[0])
        facts.append([title, pills[0] if pills else "", prop, excerpt, evidence,
                      " · ".join(pills[1:]), visual])
    n = re.search(r"/\s*(\d+)$", get("命中 "))
    expected = int(n[1]) if n else None
    r, r_reason = read_r(r_label, facts, expected)
    # A pending or failed visual verdict does not block the text-only score.
    unresolved = any(f[1] in ("待核", "评审异常") for f in facts)
    if r is not None or (unresolved and expected in (None, len(facts))):
        text, text_reason = text_only_r(facts, sources)
    else:
        text, text_reason = None, r_reason
    # Read heading siblings, never treating the nested gold JSON as candidate text.
    sections = defaultdict(list)
    body = next(node.find("div", "casebody"), None)
    if body:
        content = next((c for c in body.children if isinstance(c, Node) and c.tag == "div"), None)
        heading = ""
        for item in content.children if content else []:
            if not isinstance(item, Node):
                continue
            if item.tag == "h3":
                heading = item.text().split(" · ")[0]
            elif item.tag in ("pre", "p", "blockquote", "span"):
                sections[heading].append(item.text())
    summary = "\n".join(sections["模型摘要"])
    interpretation = "\n".join(sections["模型解读"])
    if "缺少预测行" in badges:
        mos = r = text = None
        mos_reason = r_reason = text_reason = "缺少预测行"
    elif "模型报错" in badges:
        if summary in ("", "（空答）"):
            mos, mos_reason = None, "模型报错且缺摘要"
        if interpretation in ("", "（空答）"):
            r = text = None
            r_reason = text_reason = "模型报错且缺解读"
    return dict(key=key, pkg=pkg, mos=mos, r=r, text=text, mosLabel=mos_label, rLabel=r_label,
                textLabel=f"{text:.2f}%" if text is not None else "N/A",
                visualCount=sum(f[6] is True for f in facts),
                why={"mos": mos_reason, "r": r_reason, "text": text_reason}, facts=facts, summary=summary,
                interpretation=interpretation, gold="\n".join(sections["金标摘要"]),
                reason="\n".join(sections["评分依据"]), extras="\n".join(sections["金标外的额外断言"]),
                flags=badges[3:], pictures=pictures)


def read_report(path, issues):
    parser = ReportReader(issues)
    parser.feed(path.read_text(encoding="utf-8-sig"))
    parser.close()
    parser.discard_partial()
    return parser.cases


def human_score(case):
    scores = case.get("scores")
    if not isinstance(scores, dict):
        raise ValueError("缺少 scores")
    parts = {k: number(scores.get(k)) for k in FIELDS}
    total = scores.get("_total")
    if total in (None, ""):
        total = case.get("_total", scores.get("total", case.get("total")))
    complete = all(v is not None and 0 <= v <= 100 for v in parts.values())
    summed = round(fsum(parts.values()), 10) if complete else None
    if total in (None, ""):
        if summed is None:
            raise ValueError("缺总分且六项分数不完整")
        value, source = summed, "六项相加"
    else:
        value, source = number(total), "文件总分"
    if value is None or not 0 <= value <= 100:
        raise ValueError("人工总分不在 0～100 内")
    warning = ""
    if summed is not None and abs(value - summed) > 1e-8:
        warning = f"六项和为 {summed:g}，采用文件总分 {value:g}"
    return value, source, parts, warning


def package_for(doc, path, packages):
    # In actual exports lang can be a case name ("ppt"). Resolve explicit
    # package names first, including 评分结果_ar_demo_package_ztt.json.
    task = normalized(doc.get("taskName"))
    named = set()
    for text in (task, path.stem):
        if text in packages:
            named.add(text)
            continue
        named.update(re.findall(r"(?<![A-Za-z0-9])([A-Za-z]{2,3}_demo_package)(?![A-Za-z0-9])", text))
    if len(named) > 1:
        raise ValueError("包名冲突，跳过该文件 · " + " / ".join(sorted(named)))
    if named:
        return named.pop()
    if task + "_demo_package" in packages:
        return task + "_demo_package"
    for hint in (path.stem, normalized(doc.get("lang"))):
        if hint in packages:
            return hint
        if hint + "_demo_package" in packages:
            return hint + "_demo_package"
    return task or path.stem


def read_humans(directory, packages, issues):
    records = []
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".json")
    for path in files:
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(doc, dict) or not isinstance(doc.get("cases"), list):
                raise ValueError("未找到 cases 数组")
            pkg = package_for(doc, path, packages)
        except (OSError, ValueError, RecursionError) as exc:
            issues.append(("人工文件", path.name, str(exc)))
            continue
        for i, item in enumerate(doc["cases"], 1):
            origin = f"{path.name} · 第 {i} 条"
            if not isinstance(item, dict):
                issues.append(("人工格式", origin, "案例应为对象"))
                continue
            name = normalized(item.get("name")) or normalized(item.get("image_name"))
            rel = normalized(item.get("relative_path")) or name
            try:
                check_path(rel)
                total, source, parts, warning = human_score(item)
            except ValueError as exc:
                issues.append(("人工缺项", f"{pkg}/{rel}", f"{origin} · {exc}"))
                continue
            if warning:
                issues.append(("分数核对", f"{pkg}/{rel}", f"{origin} · {warning}"))
            remarks = item.get("remarks") or {}
            if not isinstance(remarks, dict):
                remarks = {"备注": remarks}
            notes = [[FIELDS.get(k, k), str(v)] for k, v in remarks.items() if v not in (None, "")]
            records.append(dict(pkg=pkg, rel=rel, name=name, human=total, origin=origin,
                                source=source, parts=parts, notes=notes,
                                answered={k: item.get(k) for k in ("ai_summary_results", "ai_interpret_results")}))
    if not files:
        issues.append(("人工文件", directory.name, "目录中没有 JSON 文件"))
    return records, len(files)


def image_aliases(row):
    pkg, _, rest = row["key"].split("/", 2)
    lang = pkg.removesuffix("_demo_package")
    for name in {rest, rest.split("/")[-1], f"originals/{rest}", f"{lang}/{rest}", row["key"]}:
        name = normalized(name)
        yield name
        yield str(PurePosixPath(name).with_suffix(""))


def match_cases(ai, human, issues):
    index, claimed = defaultdict(set), defaultdict(list)
    for i, row in enumerate(ai):
        for name in image_aliases(row):
            index[row["pkg"], name].add(i)
    for h in human:
        pkg, rel = h["pkg"], h["rel"]
        ids = index.get((pkg, rel), set())
        if h["name"] and h["name"] != rel:
            ids = ids & index.get((pkg, h["name"]), set())
        if len(ids) != 1:
            reason = "匹配到多张图，需指定完整相对路径" if ids else "AI 报告无对应案例或路径冲突"
            issues.append(("人工未匹配", f"{pkg}/{rel}", f"{h['origin']} · {reason}"))
            continue
        claimed[next(iter(ids))].append(h)

    pairs = []
    for i, row in enumerate(ai):
        candidates = claimed.get(i, [])
        if not candidates:
            issues.append(("AI 未匹配", row["key"], "无唯一有效的人工记录"))
            continue
        first = candidates[0]
        if len(candidates) > 1:
            files = "、".join(h["origin"] for h in candidates)
            if any(any(h[k] != first[k] for k in ("human", "parts", "notes", "answered"))
                   for h in candidates[1:]):
                issues.append(("人工冲突", row["key"], f"多份评分不一致，跳过 · {files}"))
                continue
            issues.append(("人工重复", row["key"], f"内容相同，仅计一次 · {files}"))
        pair = {**row, **first, "why": row["why"].copy()}
        answers = pair.pop("answered")
        for task, field, attr in (("mos", "ai_summary_results", "summary"),
                                  ("r", "ai_interpret_results", "interpretation"),
                                  ("text", "ai_interpret_results", "interpretation")):
            original = answers[field]
            if isinstance(original, str) and original.strip() != pair[attr].strip():
                pair[task] = None
                pair["why"][task] = "人工文件中的回答与 AI 报告不同"
        omissions = defaultdict(list)
        for task, reason in pair["why"].items():
            if pair[task] is None:
                omissions[reason].append(TASKS[task])
        for reason, titles in omissions.items():
            issues.append(("、".join(titles) + " 未计", row["key"], reason))
        pairs.append(pair)
    return pairs


def midranks(values):
    """Rank 1 is best. A tie occupies the mean of its one-based positions."""
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[i]] == values[order[j]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = (i + 1 + j) / 2
        i = j
    return ranks


def rank_correlation(rx, ry):
    # Pearson correlation on midranks, including ties. Both means are (n+1)/2.
    center = (len(rx) + 1) / 2
    x = [r - center for r in rx]
    y = [r - center for r in ry]
    den = sqrt(fsum(a*a for a in x) * fsum(b*b for b in y))
    return fsum(a*b for a, b in zip(x, y)) / den if den else None


def bootstrap(x, y, z=None):
    """Resample matched images for rho, or paired delta rho when z is supplied."""
    n = len(x)
    if n < 10:
        return None
    rng = random.Random(261202)
    correlations = []
    for _ in range(1000):
        ids = rng.choices(range(n), k=n)
        human = midranks([x[i] for i in ids])
        rho = rank_correlation(human, midranks([y[i] for i in ids]))
        other = rank_correlation(human, midranks([z[i] for i in ids])) if z is not None else 0
        if rho is not None and other is not None:
            correlations.append(rho - other)
    if len(correlations) < 950:
        return None
    correlations.sort()
    return [correlations[round(q * (len(correlations)-1))] for q in (0.025, 0.975)]


def conclusion(task, n, rho, ci, agree, reverse, total):
    name = TASKS[task]
    if n < 2:
        return f"{name} 有效样本不足两张，无法比较排序。"
    if rho is None:
        return f"{name} 与人工总分中至少有一方全为同分，无法判断排序相关性。"
    if ci and ci[0] > 0 and agree > reverse:
        verdict = f"本批数据支持用{name}辅助区分回答的相对质量。"
    elif ci and ci[1] < 0:
        verdict = f"本批{name}与人工排序呈负相关，需优先检查配对和评分规则。"
    elif not ci:
        verdict = "有效样本或分数变化有限，结果仅供探索。"
    else:
        verdict = "本批证据不足以支持稳定的同向排序。"
    return (f"{verdict} {n} 张图的 ρ 为 {rho:.3f}。人工分出高低的 {total} 对中，"
            f"{agree} 对同序，{reverse} 对逆序，{total-agree-reverse} 对 AI 同分。")


def compare(rows, ids, task):
    included = [i for i in ids if rows[i][task] is not None]
    x = [rows[i]["human"] for i in included]
    y = [rows[i][task] for i in included]
    rx, ry = midranks(x), midranks(y)
    rho = rank_correlation(rx, ry)
    ci = bootstrap(x, y) if rho is not None else None
    agree = reverse = ai_tie = human_tie = 0
    for i, j in combinations(range(len(included)), 2):
        if x[i] == x[j]:
            human_tie += 1
        elif y[i] == y[j]:
            ai_tie += 1
        elif (x[i] > x[j]) == (y[i] > y[j]):
            agree += 1
        else:
            reverse += 1
    total = agree + reverse + ai_tie
    n = len(included)
    return dict(n=n, rho=rho, ci=ci, ranks=dict(zip(included, zip(rx, ry))),
                agree=agree, reverse=reverse, aiTie=ai_tie, humanTie=human_tie,
                total=total, rate=agree / total if total else None,
                verdict=conclusion(task, n, rho, ci, agree, reverse, total))


def paired_scores(rows, ids, stats):
    """Compare two scoring rules on exactly the same images, including human ranks."""
    common = [i for i in ids if rows[i]["r"] is not None and rows[i]["text"] is not None]
    n = len(common)
    both = {t: stats[t].copy() if stats[t]["n"] == n else compare(rows, common, t)
            for t in ("r", "text")}
    visual = sum(rows[i]["visualCount"] > 0 for i in common)
    changed = sum(rows[i]["r"] != rows[i]["text"] for i in common)
    a, b = both["r"], both["text"]
    delta = interval = rate_delta = None
    if a["rate"] is not None:
        rate_delta = a["rate"] - b["rate"]
    if a["rho"] is not None and b["rho"] is not None:
        delta = a["rho"] - b["rho"]
        if changed:
            interval = bootstrap([rows[i]["human"] for i in common],
                                 [rows[i]["r"] for i in common], [rows[i]["text"] for i in common])
    if not n:
        note = "没有两版均有效的图片，请查看排除原因。"
    elif not visual:
        note = "共同样本没有标注为纯视觉的命题，两版计分相同。"
    elif not changed:
        note = "计入视觉命题后，共同样本的单图分数均未改变。"
    elif delta is None:
        note = "样本不足或分数相同，无法比较两版的排序相关性。"
    elif abs(delta) < 0.0005:
        note = "两版与人工排序的相关系数差异小于 0.0005。"
    else:
        name = "含视觉版" if delta > 0 else "不含视觉版"
        note = f"在这批共同图片上，{name}与人工总分的排序相关性更高。"
        if not interval or interval[0] <= 0 <= interval[1]:
            note += "现有证据不足以判断这一差异是否稳定。"
    return dict(**both, n=n, visual=visual, changed=changed, delta=delta,
                ci=interval, rateDelta=rate_delta, note=note)


def analyze(rows):
    scopes = defaultdict(list)
    for i, row in enumerate(rows):
        scopes[row["pkg"]].append(i)
    all_ids = list(range(len(rows)))
    result = []
    for name, ids in [("", all_ids), *sorted(scopes.items())]:
        stats = {task: compare(rows, ids, task) for task in TASKS}
        result.append(dict(name=name, ids=ids, paired=paired_scores(rows, ids, stats), **stats))
    for groups, tasks in ((result, TASKS), ([s["paired"] for s in result], ("r", "text"))):
        for task in tasks:
            by_package = [s[task]["rho"] for s in groups[1:] if s[task]["rho"] is not None]
            if len(by_package) > 1:
                positive = sum(x > 0 for x in by_package)
                groups[0][task]["verdict"] += (
                    f" 分包后，{len(by_package)} 个可计算的数据包中有 {positive} 个呈正相关。")
                if min(by_package) < 0 < max(by_package):
                    groups[0][task]["verdict"] += "不同包的方向有差异，需分包复核。"
    return result


def image_url(root, key, output):
    # Ignore any external URL in untrusted HTML. Use only the validated case key.
    try:
        path = Path(os.path.relpath(root.joinpath(*key.split("/")), output.parent))
    except ValueError as exc:
        raise ValueError("图片与报告需要位于可使用相对路径的同一磁盘") from exc
    return quote(path.as_posix(), safe="/")


def safe_json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e"))


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    out = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(out.name)
    try:
        with out:
            out.write(PAGE.replace("{{DATA}}", safe_json(data)))
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>人工与 AI 评分对比</title>
<style>
:root{--ink:#172f3e;--muted:#506878;--line:#dbe4e8;--paper:#f3f6f7;--teal:#08766c;--blue:#365ba2;
--light:#e3f4ef;--red:#b4482b;--gray:#9aaebc}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1240px;margin:auto;padding:32px 4% 70px}
header,.line,.tools,nav,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:12px}
header,.line{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:20px}
a,.link{color:var(--teal);text-underline-offset:4px}
nav a{text-decoration:none;font-weight:600}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(23px,3vw,30px);letter-spacing:.03em}
h2{font-size:20px}h3{font-size:16px}
section{margin-top:24px;scroll-margin-top:14px}
small,.hint,.axis{color:var(--muted);font-size:13px}
.hint{margin:6px 0}
button,input,select{font:inherit;background:white;color:inherit;border-radius:8px;border:1px solid #bfcfd5;padding:7px 11px;max-width:100%}
button,select,summary{cursor:pointer}
button:hover,summary:hover,.link:hover{color:var(--teal)}
:focus-visible{outline:3px solid #dd9340;outline-offset:3px}
.tabs{display:flex;background:#e3eaee;border-radius:9px;padding:4px}
.tabs button{background:transparent;border:0;color:var(--muted);font-weight:600;padding:7px 19px}
.tabs [aria-pressed=true]{background:white;color:var(--teal);box-shadow:0 1px 4px #28475714}
.panel,.item,.guide{background:white;border:1px solid var(--line);border-radius:13px;min-width:0}
.panel{padding:18px 20px}
#paired:not([hidden]){display:grid;grid-template-columns:1fr 1.1fr;align-items:center;gap:10px 22px;margin-top:14px}
#paired .scroll{min-width:0}
#paired th,#paired td{padding:6px 9px}
#paired .selected{background:var(--light);color:var(--teal);font-weight:600}
#paired .hint{margin-bottom:0}
#summary{margin-top:14px;border-top:3px solid var(--teal)}
.metrics{display:grid;grid-template-columns:1fr 1.2fr 1fr;gap:16px}
.stat b{display:block;font-size:clamp(23px,3.2vw,36px);line-height:1.35;margin:4px 0;color:var(--teal)}
.stat label{font-weight:600}
#verdict{background:#eef7f5;padding:12px 14px;border-radius:8px;margin:16px 0 10px}
.bar{display:flex;border-radius:6px;overflow:hidden;margin:12px 0 8px;height:16px;background:var(--paper)}
.legend{gap:8px 20px;font-size:13px;color:var(--muted)}
.legend span:before{content:"";display:inline-block;width:10px;height:10px;background:var(--c);border-radius:3px;margin-right:6px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:16px 0}
.plot{display:flex;align-items:center;justify-content:center;min-height:215px}
svg{width:100%;display:block;font:12px system-ui,sans-serif;fill:var(--muted);overflow:visible}
circle.point{cursor:pointer;fill:var(--blue);fill-opacity:.64;stroke:white;stroke-width:1}
circle.point:hover,circle.point:focus{fill:var(--teal);fill-opacity:1;stroke:var(--ink)}
.jump{border:0;background:none;padding:0;text-align:left;color:var(--teal);text-decoration:underline;text-underline-offset:3px}
.jump:disabled{cursor:default;color:var(--muted);text-decoration:none}
.diff{display:grid;grid-template-columns:minmax(85px,34%) 1fr 84px;align-items:center;gap:12px;
width:100%;border:0;border-radius:4px;padding:9px 0;text-align:left;font-size:13px}
.diff:hover{background:var(--paper)}
.diff .short{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.track{height:2px;background:var(--line);position:relative}
.track i,.track b,.track em{position:absolute;top:50%;transform:translate(-50%,-50%);border-radius:6px}
.track i{height:3px;background:#9bb1c9}
.diff>span:last-child{white-space:nowrap;font-size:12px}
.track b{border:2px solid var(--blue);width:12px;height:12px;background:white}
.track em{width:9px;height:9px;background:var(--teal)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{font-weight:400;text-align:right;padding:10px;border-bottom:1px solid var(--line)}
th{color:var(--muted);background:#f6f9fa;font-size:13px}
td:first-child,th:first-child{text-align:left}
#breakdown th[colspan]{text-align:center}
#breakdown th[colspan],#breakdown td:nth-child(3n),#breakdown tr+tr th:nth-child(3n+1){border-left:1px solid var(--line)}
#breakdown tr+tr th{text-align:right}
tr.active td{background:var(--light);font-weight:600}
tr:last-child td{border-bottom:none}
.guide{margin-top:12px;padding:0 17px}
summary{font-weight:600;padding:13px 0}
.guide p{margin:0 0 12px;color:var(--muted);font-size:14px}
.tools{margin:14px 0}
.tools input{flex:1;min-width:155px}
.item{margin:7px 0;scroll-margin-top:14px}
.item>summary{padding:15px;display:grid;grid-template-columns:minmax(145px,1.65fr) repeat(3,minmax(90px,1.1fr)) minmax(60px,.8fr) minmax(96px,1fr);
gap:12px;align-items:center;list-style:none}
.item>summary::-webkit-details-marker{display:none}
.item>summary>span{min-width:0}
.item small{font-weight:400;display:block}
.item[open]>summary{background:#edf5f4;border-radius:13px 13px 0 0}
.name:before{content:"＋";margin-right:7px;color:var(--teal)}
.item[open] .name:before{content:"－"}
.teal{color:var(--teal)}.blue{color:var(--blue)}.red{color:var(--red)}
.detail{padding:15px 18px 22px;display:grid;grid-template-columns:minmax(140px,31%) minmax(0,1fr);gap:20px}
figure{margin:0;align-self:start;position:sticky;top:12px}
img{display:block;width:100%;max-height:70vh;object-fit:contain;background:var(--paper);border-radius:8px}
.detail h3{margin:14px 0 5px}.detail h3:first-child{margin-top:0}
.text{white-space:pre-wrap;unicode-bidi:plaintext;margin:5px 0;padding:9px 12px;background:#f4f7f9;border-radius:7px;font-size:14px}
.mini{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0}
.mini span{background:#edf2f6;border-radius:4px;font-size:13px;padding:3px 7px}
.fact{padding:9px 0;border-top:1px solid var(--line);font-size:14px}
#log table{white-space:normal;table-layout:fixed}
#log td,#log th{text-align:left;vertical-align:top}
#log th:first-child{width:20%}
.empty{color:var(--muted);padding:20px 0}
footer{margin-top:24px}
@media(max-width:1000px){#paired:not([hidden]){grid-template-columns:1fr}.grid{grid-template-columns:1fr}.item>summary{gap:7px;padding:12px}.detail{grid-template-columns:1fr}figure{position:static}}
@media(max-width:720px){.item>summary{grid-template-columns:repeat(2,minmax(0,1fr))}.item>summary>span:first-child{grid-column:1/-1}}
@media(max-width:620px){main{padding:17px 12px 42px}.panel{padding:14px}.metrics{grid-template-columns:1fr 1fr;gap:9px}
.stat:last-child{grid-column:1/-1;display:flex;align-items:center;gap:10px;flex-wrap:wrap}.stat label{font-size:14px}
.tools>*{flex-basis:100%}.detail{padding:10px 12px}
#log td,#log th{font-size:12px;padding:5px}.diff{grid-template-columns:minmax(68px,32%) 1fr 77px;gap:9px}
.tabs{width:100%}.tabs button{padding:6px 3px;flex:1;font-size:14px}.legend{gap:5px 13px}
#paired th,#paired td{font-size:12px;padding:6px 3px}#overview select{font-size:13px;padding:7px}}
</style>
</head>
<body>
<main id="top">
<header><div><h1>人工与 AI 评分对比</h1><p id="files" class="hint"></p></div>
<nav><a href="#packages">按语种</a><a href="#cases">案例排名</a><a href="#log">配对核对</a></nav></header>
<p class="hint" id="coverage"></p>
<section class="line" id="overview">
<div class="tabs" role="group" aria-label="选择 AI 评分">
<button type="button" data-task="r" aria-pressed="true">含视觉 R</button>
<button type="button" data-task="text" aria-pressed="false">不含视觉 R</button>
<button type="button" data-task="mos" aria-pressed="false">摘要评分</button></div>
<div class="line"><select id="sample" aria-label="解读排名样本">
<option value="common">两版共同有效图</option><option value="all">各版全部有效图</option></select>
<select id="scope" aria-label="统计范围"></select></div>
</section>
<div class="panel" id="paired" aria-live="polite"></div>
<div class="panel" id="summary">
<div class="metrics" id="metrics"></div><p id="verdict" aria-live="polite"></p>
<p class="hint" id="context"></p>
<div id="pairs"></div></div>
<div class="grid">
<div class="panel"><h3>人工总分与 AI 评分</h3>
<p class="hint">横轴为人工总分，点的大小表示案例数。选择一个点可查看对应案例。</p>
<div class="plot" id="plot"></div><div id="pointInfo" class="hint" aria-live="polite"></div></div>
<div class="panel"><h3>名次差最大的案例</h3>
<p class="hint">左侧名次靠前，线越长分歧越大。选择案例可展开详情。</p>
<div class="legend"><span style="--c:var(--blue)">人工名次</span><span style="--c:var(--teal)">AI 名次</span></div>
<div id="gaps"></div></div></div>
<section id="packages" class="panel"><h2>各语种的排序一致性</h2>
<p class="hint" id="groupHint"></p>
<div id="breakdown" class="scroll"></div></section>
<details class="guide"><summary>如何阅读排名与结论</summary>
<p>人工按百分制总分排名。文件有明确总分时使用该值，否则将图像准确性、完整性、推断、结构、语言、场景六项相加。两版解读沿用同一人工总分、同一模型回答和同一批命题判定。摘要沿用原报告的 1 至 5 分，单独与人工总分比较。</p>
<p><b>含视觉 R</b> 沿用原报告的全部命题。<b>不含视觉 R</b> 仅移除金标中 src 为空字符串的纯视觉命题。同一块内的文字命题保留。画面说明 ps 本身不单独计分。两版均未重新调用评审模型，无法由此推断评审时隐藏图片会有什么影响。</p>
<p>每图按重要性等级计算命中率（命中数 ÷ 该级命题数）。5 至 1 级的权重依次为 16、8、4、2、1。R = Σ（该级命中率 × 权重）÷ Σ 权重。每版仅对保留命题的等级求和。剔除后没有文字命题或缺少可靠来源时，不含视觉 R 显示 N/A。含视觉 R 优先由逐项判定还原精度，缺少逐项信息时使用报告显示的百分比。</p>
<p>两版对照始终基于人工与两版 R 都有效的同一批图片，差值均按含视觉减去不含视觉计算。下方图表和排名默认使用共同样本，也可切换到各版全部有效图。若仅视觉命题待核或异常，文字判定完整时仍可计入不含视觉版的全部有效图。</p>
<p>最高分为第 1 名，同分取平均名次。Spearman ρ 为两组名次的相关系数，取值从 −1 到 1，越接近 1 表示排序越相似。少于两张图或任意一边全部同分时显示 N/A。</p>
<p>两两一致率的分母是人工分出高低的案例对数。分子是 AI 与人工同序的对数。逆序、AI 同分单列，人工同分对不计入分母。不同案例对可能共用同一张图，不能当作独立样本。</p>
<p>金标中的 additional_info 提供背景，未提及不扣分。模型在金标外新增的无依据断言单列复核，不直接改变 R 或专项错误率。若新增内容与金标命题冲突，该命题可判未命中。误导性的摘要扩写会影响摘要评分。人工评分中已有的扣分保留。</p>
<p>有效图不少于 10 张时，对配对图片做 1,000 次有放回抽样，每次重新排名。至少 950 次可计算时报告 ρ 的 2.5% 和 97.5% 分位数。有分数变化且两版 ρ 均有效时，Δρ 区间用同批抽样中两版 ρ 的差计算。单版 ρ 区间下界为正且同序多于逆序时，才报告对辅助排序有支持。该规则仅用于探索。</p>
<p>按数据包与图片路径或唯一文件名匹配，保留编号。缺预测行、待核区间及评审异常不作为有效分数。若人工文件未附回答，图片匹配无法确认双方评价了同一版输出。请核对模型、批次和原文。排序相关性无法单独证明分值准确或评分权重最优。</p>
</details>
<section id="cases"><div class="line"><h2>逐图排名与评分依据</h2><small id="shown"></small></div>
<div class="tools"><input id="query" type="search" aria-label="搜索案例" placeholder="搜索文件名、回答、人工备注">
<select id="order" aria-label="排序">
<option value="gap">名次差从大到小</option><option value="human">人工分从高到低</option>
<option value="visual">两版 R 差值绝对值从大到小</option>
<option value="ai">AI 分从高到低</option><option value="higher">AI 排名更靠前优先</option>
<option value="lower">AI 排名更靠后优先</option><option value="name">按文件名</option></select>
<select id="subset" aria-label="显示范围"><option value="all">同图匹配的全部案例</option>
<option value="ranked">已纳入本项排名</option><option value="excluded">本项未计入</option></select>
<button id="clear" type="button">重置列表</button></div>
<p class="hint">列表筛选不改变统计范围。每个案例都可展开查看人工备注、模型原文和判定证据。</p>
<div id="list"></div></section>
<details class="guide" id="log"><summary id="auditTitle"></summary><div id="audit"></div></details>
<footer><a href="#top">回到顶部 ↑</a></footer>
</main>
<script id="payload" type="application/json">{{DATA}}</script>


<script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('payload').textContent);
const {rows,groups,issues}=data;
const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=x=>x==null?'N/A':(100*x).toFixed(1)+'%';
const rho=x=>x==null?'N/A':x.toFixed(3);
const rank=x=>Number.isInteger(x)?String(x):x.toFixed(1);
const shortName=i=>rows[i].key.replace('_demo_package/originals/',' / ');
const aiText=(c,t)=>c[t+'Label']||'N/A';
const signed=(x,digits,unit='')=>{
  if(x==null)return 'N/A';
  const v=Number(x.toFixed(digits));
  return (v>0?'+':'')+v.toFixed(digits)+unit;
};
const difference=c=>c.r==null||c.text==null?null:c.r-c.text;
const selection=(g,t)=>t!=='mos'&&$('sample').value==='common'?g.paired[t]:g[t];
const empty=msg=>'<p class="empty">'+esc(msg)+'</p>';
let task='r', scope=groups[0], stats=scope.r;
$('files').textContent=data.file+'　·　人工评分目录 '+data.folder;
$('coverage').textContent=`AI 案例 ${data.aiCount} 张　·　人工文件 ${data.files} 个　·　有效人工记录 ${data.humanCount} 条　·　同图匹配 ${rows.length} 张　·　核对记录 ${issues.length} 条`;
$('auditTitle').textContent='配对核对与排除原因（'+issues.length+' 条）';
$('audit').innerHTML=issues.length?'<table><thead><tr><th>类别</th><th>案例或文件</th><th>原因</th></tr></thead><tbody>'+
    issues.map(a=>'<tr>'+a.map(s=>'<td>'+esc(s)+'</td>').join('')+'</tr>').join('')+'</tbody></table>':empty('未发现需要核对的记录。');
$('scope').innerHTML=groups.map((g,i)=>`<option value="${i}">${esc(g.name||'全部语种')}</option>`).join('');
function drawPaired(){
  const p=scope.paired;
  $('paired').hidden=$('sample').hidden=task==='mos';
  if(task==='mos')return;
  const ci=p.ci?'Δρ 的 95% 区间为 '+p.ci.map(rho).join(' ～ ')+'。':'';
  const row=(name,fmt,field,diff)=>`<tr><td>${name}</td>${['r','text'].map(t=>
    `<td class="${t===task?'selected':''}">${fmt(p[t][field])}</td>`).join('')}<td>${diff}</td></tr>`;
  $('paired').innerHTML=`<div><h3>两版对照 · 共同有效 ${p.n} 张</h3>
    <p class="hint">其中 ${p.visual} 张含视觉命题，${p.changed} 张的 R 发生变化。</p>
    <p>${esc(p.note)}</p><p class="hint">${ci}差值为含视觉减去不含视觉。</p></div>
    <div class="scroll"><table><thead><tr><th>与人工总分比较</th><th>含视觉</th><th>不含视觉</th><th>差值</th></tr></thead>
    <tbody>${row('Spearman ρ',rho,'rho',signed(p.delta,3))}
    ${row('两两一致率',pct,'rate',signed(p.rateDelta==null?null:p.rateDelta*100,1,' 个百分点'))}</tbody></table></div>`;
}
function drawSummary(){
  const s=stats;
  const stat=(label,value,detail)=>`<div class="stat"><label>${label}</label><b>${value}</b><small>${detail}</small></div>`;
  const ci=s.ci?'95% 区间　'+s.ci.map(rho).join(' ～ '):'未估计区间';
  $('metrics').innerHTML=stat(data.tasks[task]+' · Spearman ρ',rho(s.rho),ci)+
    stat('两两排序一致率',pct(s.rate),`同序 ${s.agree} / 可比较 ${s.total} 对`)+
    stat('有效图片',s.n+' / '+scope.ids.length,'同图匹配中有 '+(scope.ids.length-s.n)+' 张未纳入本项');
  $('verdict').textContent=s.verdict;
  $('context').textContent=(task==='mos'?'人工总分包含多个维度，和摘要分的比较仅作探索。':'单图 R 衡量已标信息的覆盖，人工总分还考虑推断、语言等维度。')+
    ' 同图只表明图片对应，请核实双方评价的是同一份回答。';
  const segments=[['同序',s.agree,'teal'],['逆序',s.reverse,'red'],['AI 同分',s.aiTie,'gray']];
  $('pairs').innerHTML=(s.total?'<div class="bar">'+segments.map(([k,n,c])=>
    `<div style="background:var(--${c});width:${100*n/s.total}%"></div>`).join('')+'</div>':'')+
    '<div class="legend">'+segments.map(([k,n,c])=>`<span style="--c:var(--${c})">${k} ${n} 对　${pct(s.total?n/s.total:null)}</span>`).join('')+
    `<small>人工同分排除 ${s.humanTie} 对</small></div>`;
  $('groupHint').textContent=($('sample').value==='common'?'两版解读使用每个包的共同有效图。':'两版解读分别使用各自的有效图，图数可能不同。')+
    ' 摘要单独排名。全部语种的排名包含跨语种比较。';
  $('breakdown').innerHTML='<table><thead><tr><th rowspan="2">数据包</th><th rowspan="2">同图</th>'+
    ['r','text','mos'].map(t=>`<th colspan="3">${data.tasks[t]}</th>`).join('')+'</tr><tr>'+
    '<th>有效图</th><th>ρ</th><th>同序率</th>'.repeat(3)+'</tr></thead><tbody>'+
    groups.map((g,i)=>`<tr class="${scope===g?'active':''}"><td><button class="jump" data-scope="${i}">${esc(g.name||'全部语种')}</button></td>
    <td>${g.ids.length}</td>${[selection(g,'r'),selection(g,'text'),g.mos].map(t=>`<td>${t.n}</td><td>${rho(t.rho)}</td><td>${pct(t.rate)}</td>`).join('')}</tr>`).join('')+'</tbody></table>';
}
function drawPlot(){
  const target=$('plot'), ids=scope.ids.filter(i=>stats.ranks[i]);
  $('pointInfo').textContent='';
  if(!ids.length){target.innerHTML=empty('本项没有可比较的图片。');return;}
  const W=Math.max(245,target.clientWidth), H=275, left=41, top=26, right=W-22, bottom=H-38;
  const xs=ids.map(i=>rows[i].human);
  let a=Math.floor(Math.min(...xs)/5)*5,b=Math.ceil(Math.max(...xs)/5)*5;
  if(b-a<10){a=Math.max(0,Math.min(a-5,90));b=a+10;}
  const base=task==='mos'?1:0,cap=task==='mos'?5:100;
  const fx=x=>left+(x-a)/(b-a)*(right-left);
  const fy=y=>bottom-(y-base)/(cap-base)*(bottom-top);
  let svg=`<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="人工与 AI 评分散点图">
      <text x="3" y="12">${data.tasks[task]}</text>
      <text x="${W/2}" y="${H-3}" text-anchor="middle">人工总分</text>`;
  for(let j=0;j<=4;j++){
    const y=base+(cap-base)*j/4;
    svg+=`<path d="M${left} ${fy(y)}H${right}" stroke="#dbe4e8" stroke-dasharray="3 3"/>
      <text text-anchor="end" x="${left-7}" y="${fy(y)+4}">${y}${task==='mos'?'':'%'}</text>`;
  }
  const steps=W>360?5:Math.min(4,b-a);
  for(let j=0;j<=steps;j++){
    const x=Math.round(a+(b-a)*j/steps);
    svg+=`<text x="${fx(x)}" y="${bottom+18}" text-anchor="middle">${x}</text>`;
  }
  const buckets=new Map();
  for(const i of ids){
    const k=rows[i].human+'_'+rows[i][task];
    if(!buckets.has(k))buckets.set(k,[]);
    buckets.get(k).push(i);
  }
  const points=Array.from(buckets.values()).sort((u,v)=>v.length-u.length);
  const label=items=>`人工 ${rows[items[0]].human} 分 · AI ${aiText(rows[items[0]],task)} · ${items.length} 张`;
  points.forEach((items,k)=>{
    const x=rows[items[0]];
    svg+=`<circle class="point" role="button" tabindex="0" aria-label="${esc(label(items))}" data-k="${k}"
       cx="${fx(x.human)}" cy="${fy(x[task])}" r="${Math.min(15,3+Math.sqrt(items.length)*2.7)}"><title>${esc(label(items))}</title></circle>`;
  });
  target.innerHTML=svg+'</svg>';
  function show(k){
    const items=points[k];
    $('pointInfo').innerHTML=esc(label(items))+'　'+items.map(i=>
      `<button class="jump" data-jump="${i}">${esc(shortName(i))}</button>`).join('　');
  }
  for(const point of target.querySelectorAll('circle')){
    const select=()=>show(+point.dataset.k);
    point.onclick=select;point.onfocus=select;
    point.onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();select();}};
  }
}
const delta=i=>stats.ranks[i][0]-stats.ranks[i][1];
function drawGaps(){
  const ids=scope.ids.filter(i=>stats.ranks[i] && delta(i)!==0).sort((i,j)=>Math.abs(delta(j))-Math.abs(delta(i)));
  const pos=r=>100*(r-1)/Math.max(1,stats.n-1);
  $('gaps').innerHTML=ids.length?ids.slice(0,7).map(i=>{
    const [h,a]=stats.ranks[i], l=pos(Math.min(h,a)), w=Math.abs(pos(h)-pos(a));
    return `<button class="diff" data-jump="${i}" title="${esc(rows[i].key)}">
      <span class="short">${esc(shortName(i))}</span><span class="track">
      <i style="width:${w}%;left:${l+w/2}%"></i><b style="left:${pos(h)}%"></b><em style="left:${pos(a)}%"></em></span>
      <span>${rank(h)} → ${rank(a)}</span></button>`;
  }).join(''):empty(stats.n<2?'有效样本不足。':'当前样本的名次一致。');
}


function details(i){
  const c=rows[i], box=s=>`<div class="text">${esc(s||'—')}</div>`;
  const reason=Object.entries(c.why).filter(([,why])=>why).map(([t,why])=>data.tasks[t]+' 未计入，'+why).join('。');
  const dims=Object.entries(data.fields).map(([k,label])=>`<span>${label} ${c.parts[k]??'—'}</span>`).join('');
  const notes=c.notes.map(([k,v])=>box(k+'　'+v)).join('')||'<p class="hint">无人工备注</p>';
  const visualCount=c.visualCount, visualHits=c.facts.filter(f=>f[6]&&f[1]==='命中').length;
  const visualLabel=x=>x==null?'<b class="red">来源待核</b>　':x?'<b class="blue">纯视觉 · 仅含视觉版计入</b>　':'';
  const facts=c.facts.map(([id,status,prop,excerpt,evidence,tags,visual])=>`<div class="fact">
    <b class="${status==='命中'?'teal':'red'}">${esc(status)}</b>　${esc(id)}　${visualLabel(visual)}${esc(tags)}
    <p>${esc(prop)}</p>${excerpt?box(excerpt):''}<small>${esc(evidence)}</small></div>`).join('');
  return `<div class="detail"><figure><a href="${esc(c.url)}" target="_blank" rel="noopener">
    <img loading="lazy" src="${esc(c.url)}" alt="${esc(c.key)}">打开原图 ↗</a>
    <p class="hint">${esc(c.key)}</p><p class="red" hidden>未找到原图，请检查图片目录。</p></figure>
    <div><h3>人工总分　${c.human} / 100</h3><small>${esc(c.origin)} · ${esc(c.source)}</small>
    <div class="mini">${dims}</div>${notes}
    ${reason?'<p class="red">'+esc(reason)+'</p>':''}
    ${c.flags.length?'<p class="hint">'+esc(c.flags.join(' · '))+'</p>':''}
    <h3>模型摘要　${esc(aiText(c,'mos'))}</h3>${box(c.summary)}
    ${c.reason?'<p class="text">'+esc(c.reason)+'</p>':''}
    ${c.gold?'<h3>金标摘要</h3>'+box(c.gold):''}
    <h3>模型解读</h3><div class="mini"><span>含视觉 R　${esc(aiText(c,'r'))}</span>
    <span>不含视觉 R　${esc(aiText(c,'text'))}</span><span>含视觉减去不含视觉　${signed(difference(c),2,' 个百分点')}</span></div>
    <p class="hint">共 ${c.facts.length} 条命题，其中已标视觉命题 ${visualCount} 条，命中 ${visualHits} 条。</p>
    ${box(c.interpretation)}
    ${c.extras?'<h3>金标外断言</h3>'+box(c.extras):''}
    ${facts?'<details><summary>逐条核对命题与依据（'+c.facts.length+' 条）</summary>'+facts+'</details>':''}
    ${c.pictures.length||visualCount?'<details><summary>画面描述 · 已标视觉命题 '+visualCount+' 条</summary><p class="hint">只有拆成命题的画面信息直接参与 R，描述本身不重复计分。</p>'+c.pictures.map(box).join('')+'</details>':''}
    </div></div>`;
}
function drawList(){
  const q=$('query').value.trim().toLowerCase(), how=$('order').value, sub=$('subset').value;
  const ids=scope.ids.filter(i=>{
    const c=rows[i];
    if((sub==='ranked'&&!stats.ranks[i])||(sub==='excluded'&&stats.ranks[i]))return false;
    return !q||[c.key,c.summary,c.interpretation,...c.notes.flat()].join(' ').toLowerCase().includes(q);
  });
  ids.sort((i,j)=>{
    const name=()=>rows[i].key.localeCompare(rows[j].key,'zh-CN',{numeric:true});
    if(how==='name')return name();
    if(how==='human')return rows[j].human-rows[i].human||name();
    if(how==='visual'){
      const size=k=>difference(rows[k])==null?-1:Math.abs(difference(rows[k]));
      return size(j)-size(i)||name();
    }
    const diff=Number(!!stats.ranks[j])-Number(!!stats.ranks[i]);
    if(diff||!stats.ranks[i])return diff||name();
    if(how==='ai')return rows[j][task]-rows[i][task]||name();
    if(how==='higher')return delta(j)-delta(i)||name();
    if(how==='lower')return delta(i)-delta(j)||name();
    return Math.abs(delta(j))-Math.abs(delta(i))||name();
  });
  $('shown').textContent=`显示 ${ids.length} / ${scope.ids.length} 张`;
  $('list').innerHTML=ids.map(i=>{
    const c=rows[i], ranks=stats.ranks[i], d=ranks?delta(i):0;
    const excluded=c[task]!=null?'另一版无分':'未计入';
    const badge=!ranks?excluded:d===0?'同名次':(d>0?'靠前 ':'靠后 ')+rank(Math.abs(d))+' 名';
    return `<details class="item" id="c${i}" data-i="${i}"><summary>
      <span><span class="name">${esc(c.key.split('/').slice(2).join('/'))}</span><small>${esc(c.pkg)}</small></span>
      <span class="blue"><small>人工总分${ranks?' · 第 '+rank(ranks[0])+' 名':''}</small>${c.human}</span>
      ${['r','text','mos'].map(t=>`<span class="${task===t?'teal':''}"><small>${data.tasks[t]}${task===t&&ranks?' · 第 '+rank(ranks[1])+' 名':''}</small>${esc(aiText(c,t))}</span>`).join('')}
      <span><small>AI 相对人工</small>${badge}</span></summary></details>`;
  }).join('')||empty('没有符合条件的案例，请检查筛选条件或配对记录。');
  for(const item of $('list').querySelectorAll('.item')){
    item.ontoggle=()=>{
      if(item.open&&!item.querySelector('.detail'))item.insertAdjacentHTML('beforeend',details(+item.dataset.i));
    };
  }
}
function draw(){
  scope=groups[+$('scope').value];
  stats=selection(scope,task);
  document.querySelectorAll('[data-task]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.task===task)));
  drawPaired();drawSummary();drawPlot();drawGaps();drawList();
}
function clearList(){
  $('query').value='';$('order').value='gap';$('subset').value='all';drawList();
}
document.addEventListener('click',e=>{
  const b=e.target.closest('button');
  if(!b)return;
  if(b.dataset.task){task=b.dataset.task;draw();}
  if(b.hasAttribute('data-scope')){
    $('scope').value=b.dataset.scope;draw();$('overview').scrollIntoView();
  }
  if(b.hasAttribute('data-jump')){
    const id='c'+b.dataset.jump;
    if(!$(id))clearList();
    $(id).open=true;$(id).scrollIntoView({block:'start'});
  }
});
$('list').addEventListener('error',e=>{
  if(e.target.tagName==='IMG')e.target.closest('figure').querySelector('.red').hidden=false;
},true);
$('scope').onchange=$('sample').onchange=draw;
$('clear').onclick=clearList;
for(const key of ['order','subset','query'])$(key).oninput=drawList;
$('log').open=!rows.length;
document.querySelector('a[href="#log"]').onclick=()=>{$('log').open=true;};
window.addEventListener('resize',drawPlot);
draw();
</script>
</body></html>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="离线比较含视觉 R、不含视觉 R、摘要评分与人工总分的排序")
    default = Path("ours_evaluation.html")
    if not default.is_file():
        default = Path(__file__).resolve().parent / "image" / "261202" / default
    parser.add_argument("--html", type=Path, default=default, help="AI 评分 HTML 的路径")
    parser.add_argument("--human-dir", "--human", type=Path, help="人工 JSON 目录，默认 HTML 旁的 human/ 或同目录")
    parser.add_argument("--image-root", type=Path, help="各数据包的父目录，默认 HTML 所在目录")
    parser.add_argument("-o", "--output", type=Path, help="新 HTML 路径，默认保存到输入 HTML 同目录")
    args = parser.parse_args(argv)
    try:
        html = args.html.expanduser().resolve()
        parent = html.parent
        fallback = parent / "human" if (parent / "human").is_dir() else parent
        human_dir = (args.human_dir or fallback).expanduser().resolve()
        root = (args.image_root or parent).expanduser().resolve()
        name = html.stem.removesuffix("_evaluation") + "_comparison.html"
        out = (args.output or parent / name).expanduser().resolve()
        if not html.is_file() or not human_dir.is_dir():
            raise ValueError(f"请检查输入 HTML {html} 和人工评分目录 {human_dir}")
        if out == html or out.suffix.lower() not in (".html", ".htm"):
            raise ValueError("输出须为另一个 HTML 文件，不能覆盖输入")
        issues = []
        ai = read_report(html, issues)
        if not ai:
            issues.append(("AI 文件", html.name, "未找到 evaluate.py 的有效案例，请检查输入"))
        humans, files = read_humans(human_dir, {r["pkg"] for r in ai}, issues)
        rows = match_cases(ai, humans, issues)
        for row in rows:
            row["url"] = image_url(root, row["key"], out)
        print(f"[配对] AI {len(ai)} 张  人工 {len(humans)} 条（{files} 个文件）  同图 {len(rows)} 张", flush=True)
        groups = analyze(rows)
        paired = groups[0]["paired"]
        delta = f"{paired['delta']:+.3f}" if paired["delta"] is not None else "N/A"
        print(f"[两版共同有效] {paired['n']} 张  含视觉命题 {paired['visual']} 张  "
              f"分数变化 {paired['changed']} 张  Δρ（含视觉减不含视觉）{delta}  {paired['note']}", flush=True)
        for task, title in TASKS.items():
            selected = groups[0] if task == "mos" else paired
            print(f"[{title}] {selected[task]['verdict']}", flush=True)
        data = dict(file=html.name, folder=human_dir.name, fields=FIELDS, tasks=TASKS, aiCount=len(ai),
                    humanCount=len(humans), files=files, rows=rows, groups=groups, issues=issues)
        write_report(out, data)
        if issues:
            print(f"[核对] {len(issues)} 条记录，详见报告末尾")
        print(f"[报告] {out}")
        return 0
    except (ValueError, OSError) as exc:
        print(f"[停止] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
