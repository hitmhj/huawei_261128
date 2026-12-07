"""Interactive Linux launch wizard using the existing annotation CLI."""
import argparse
from pathlib import Path
import shlex
import sys

from .__main__ import inside_project, load_settings, main as run_cli, output_path
from .bundle import load_bundle
from .config import PROJECT
from .environment import load_sdk
from .pipeline import discover
from .schema import Invalid, require


def yes_no(message, default=True):
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        answer = input(f"{message} {suffix} ").strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        print("请输入 y、yes、n 或 no。")


def confirm_path(label, value, resolve):
    while True:
        try:
            path = resolve(value)
            if yes_no(f"{label}是 {path}，确认吗？"):
                return path
        except (Invalid, OSError, ValueError) as exc:
            print(f"路径检查失败：{exc}")
        value = input(f"请输入{label}（相对项目根目录或项目内绝对路径）：").strip()


def number(label, value, lo, hi, kind=int):
    while True:
        answer = input(f"{label} [{value}]：").strip()
        try:
            parsed = kind(answer) if answer else kind(value)
            if lo <= parsed <= hi:
                return parsed
        except (TypeError, ValueError):
            pass
        print(f"请输入 {lo} 至 {hi} 范围内的数值。")


def image_path(value):
    path = inside_project(value)
    discover(path)
    return path


def sdk_available():
    try:
        load_sdk()
    except RuntimeError as exc:
        require(False, "sdk", str(exc))


def validate_api(api):
    for key in ("sub_account_name", "model", "judge_model", "model_agent"):
        value = api[key]
        require(isinstance(value, str) and bool(value.strip()), "config", f"请填写 api.{key}")
    account = api["sub_account_name"].strip()
    require(not any(word in account.lower() for word in ("填写", "your_", "example", "placeholder")),
            "config", "请将 api.sub_account_name 的示例文字替换为真实子账号")
    for key in ("timeout_seconds", "max_image_bytes"):
        require(type(api[key]) is int and api[key] > 0, "config", f"api.{key} 必须是正整数")


def checkpoint_path(value):
    path = inside_project(value)
    require(path.is_dir() and (path / "checkpoints").is_dir(), "path",
            "请选择含 checkpoints 的轮次或 production 目录")
    return path


def report_path(value):
    path = inside_project(value)
    require(path.suffix.lower() in {".html", ".htm", ".txt"}, "path", "报告文件后缀应为 .html 或 .txt")
    return path


def export_report(config):
    from export_checkpoints_html import main as export_checkpoints

    settings = load_settings(config)["pipeline"]
    default_run = output_path(settings["run_name"], settings["output_root"]) / "round_01"
    print("导出已完成的检查点，筛选条件和保存位置由下列选项确定。")
    run = confirm_path("检查点结果目录", str(default_run), checkpoint_path)
    images = confirm_path("图片根目录", settings["image_dir"], inside_project)
    as_text = yes_no("是否使用 TXT 后缀，方便复制到本机保存为 HTML？")
    default_output = images / ("checkpoint_preview.txt" if as_text else "checkpoint_preview.html")
    output = confirm_path("报告文件", str(default_output), report_path)
    require_additional = yes_no("是否要求额外信息阶段也已完成（四阶段完整）？", False)
    interval = number("定时导出间隔秒数（0 表示仅导出一次）", 0, 0, 86400)
    args = ["--run", str(run), "--images", str(images), "--output", str(output)]
    if require_additional:
        args.append("--require-additional")
    if interval:
        args.extend(["--watch", str(interval)])
    print("导出命令：" + shlex.join([sys.executable, "export_checkpoints_html.py", *args]))
    if not yes_no("确认生成展示报告？"):
        print("已取消。")
        return 0
    return export_checkpoints(args)


def collect_submission(config):
    from collect_submission import main as collect_main

    print("收集已有阶段产物到 submission 提交包；来源目录取本次运行目录，无需选择。")
    return collect_main(["--config", config])


def launch(config):
    settings = load_settings(config)
    pipeline, api = settings["pipeline"], settings["api"]
    validate_api(api)
    sdk_available()
    print(f"项目目录：{PROJECT}\n配置文件：{inside_project(config)}\nPython：{sys.executable}")
    print(f"接口：华为 hm_aigc；标注模型：{api['model']}；质检模型：{api['judge_model']}")
    print("子账号已填写。")
    images = confirm_path("图片目录", pipeline["image_dir"], image_path)
    count = len(discover(images))
    print(f"递归发现 {count} 张支持格式的图片。")
    output = confirm_path("输出目录", pipeline["run_name"],
                          lambda value: output_path(value, pipeline["output_root"]))
    require(not output.is_relative_to(images) and not images.is_relative_to(output),
            "path", "图片目录与输出目录必须互不包含")
    cycling = yes_no("是否执行循环迭代，达标后自动全量生产？")
    bundle = None
    if not cycling:
        print("单次流程可以复用已有 Prompt 包，或进行一次试标后全量生产。")
        if yes_no("是否使用已有冻结 Prompt 包？", bool(pipeline["prompt_bundle"])):
            bundle = confirm_path("Prompt 包", pipeline["prompt_bundle"] or "output/run/prompt_bundle.json",
                                  inside_project)
            load_bundle(bundle)
    workers = number("并发线程数", pipeline["workers"], 1, 64)
    retries = number("每项最大重试次数", pipeline["max_retries"], 0, 8)
    sample_size = few_shot = rounds = rate = None
    if bundle is None:
        minimum = 2 if cycling else 1
        require(count >= minimum * (2 if cycling else 1), "image",
                "循环迭代至少需要 4 张图片；单次试标至少需要 1 张")
        sample_size = number("每批试标图片数", min(pipeline["sample_size"], count // 2) if cycling
                             else min(pipeline["sample_size"], count), minimum, count // 2 if cycling else count)
        few_shot = number("每阶段最多保留的示例数", pipeline["few_shot"], 1, 8)
    if cycling:
        rounds = number("最多迭代轮数", pipeline["max_rounds"], 2, 100)
        rate = number("整图通过率阈值（0 到 1，1 表示全部通过）", pipeline["min_pass_rate"],
                      0.000001, 1, float)
        print("通过率按完成全部四阶段及质检的图片数计算；至少用后一批验证候选 Prompt。")
    upstream_from = None
    if yes_no("是否复用另一个旧运行中已通过的元数据和粗块，从原子命题继续？", False):
        upstream_from = confirm_path(
            "旧运行目录（应包含 checkpoints，例如旧的 round_01）",
            "output/old_run/round_01",
            checkpoint_path,
        )
        require(upstream_from != output and not output.is_relative_to(upstream_from),
                "path", "复用上游时请为本次运行选择一个新的输出目录")
    # 交互向导不设 API 调用次数上限：始终以 0（不限制）运行。
    budget = production_budget = 0
    generate_html = yes_no("是否生成 HTML 可视化报告？")
    resume = False
    if output.exists():
        require(output.is_dir(), "path", "输出位置已经是文件，请更换目录")
        resume = yes_no("输出目录已存在，是否断点续跑？", pipeline["resume"])
        if not resume:
            print("已取消。请重新启动并选择新输出目录。")
            return 0
        require(pipeline["resume"] is True, "config", "续跑需要在配置中设置 pipeline.resume=true")
        print("程序会核对图片、模式和 Prompt 指纹，相容时恢复已有检查点。")
    common = ["--images", str(images), "--workers", str(workers), "--max-retries", str(retries), "--allow-api"]
    if not generate_html:
        common.append("--no-html")
    if upstream_from is not None:
        common.extend(["--reuse-upstream-from", str(upstream_from)])
    if not resume:
        common.append("--fresh")
    commands = []
    if cycling:
        commands.append(["evolve", *common, "--out", str(output), "--sample-size", str(sample_size),
                         "--few-shot", str(few_shot), "--max-rounds", str(rounds),
                         "--min-pass-rate", str(rate), "--max-requests", str(budget),
                         "--production-max-requests", str(production_budget)])
    else:
        if bundle is None:
            commands.append(["seed", *common, "--out", str(output / "seed"),
                             "--sample-size", str(sample_size), "--few-shot", str(few_shot),
                             "--max-requests", str(budget)])
            bundle = output / "seed" / "prompt_bundle.json"
        commands.append(["produce", *common, "--out", str(output / "production"),
                         "--prompt-bundle", str(bundle), "--max-requests", str(production_budget)])
    print("\n本次启动命令（选项仅对本次生效）：")
    for command in commands:
        print(shlex.join([sys.executable, "-u", "-B", "-m", "huawei_annotator", "--config", config, *command]))
    print("本次运行不限制 API 调用次数；调用次数包含标注、质检和重试，续跑会重新计数。")
    if not yes_no("确认使用华为 API 发送图片及文本并开始运行？", False):
        print("已取消。")
        return 0
    for command in commands:
        code = run_cli(["--config", config, *command])
        if code:
            print(f"阶段停止，退出码 {code}。请检查日志和输出，修复后按相同选项续跑。")
            return code
    print(f"运行完成。全量结果：{output / 'production'}")
    if generate_html:
        print(f"浏览报告：{output / 'production' / 'viewer.html'}")
    else:
        print("本次已跳过 HTML 生成，可稍后使用 viewer 命令补充生成。")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="华为标注管线交互启动")
    parser.add_argument("--config", default="configs/settings.json")
    parser.add_argument("--action", choices=("annotate", "export", "submission"), help="直接进入标注、检查点报告或提交包收集")
    args = parser.parse_args(argv)
    try:
        action = args.action
        if action is None:
            if yes_no("是否从已有检查点导出 HTML/TXT 展示报告？", False):
                action = "export"
            elif yes_no("是否收集已有阶段产物到 submission 提交包？", False):
                action = "submission"
            else:
                action = "annotate"
        if action == "export":
            return export_report(args.config)
        if action == "submission":
            return collect_submission(args.config)
        return launch(args.config)
    except (EOFError, KeyboardInterrupt):
        print("\n交互已中止。")
        return 130
    except (Invalid, OSError, ValueError, TypeError, ImportError) as exc:
        print(f"启动检查失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
