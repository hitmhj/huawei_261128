"""Interactive Linux launch wizard using the existing annotation CLI."""
import argparse
import importlib.util
from pathlib import Path
import shlex
import sys

from .__main__ import inside_project, load_settings, main as run_cli, output_path
from .bundle import load_bundle
from .config import PROJECT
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
        available = all(importlib.util.find_spec(name) is not None
                        for name in ("hmwrangler_init", "hmwrangler"))
    except (ImportError, ValueError):
        available = False
    require(available, "sdk", "当前 Python 缺少 hmwrangler_init 或 hmwrangler，请准备华为 SDK 环境")


def validate_api(api):
    for key in ("sub_account_name", "model", "judge_model", "model_agent"):
        value = api[key]
        require(isinstance(value, str) and bool(value.strip()), "config", f"请填写 api.{key}")
    account = api["sub_account_name"].strip()
    require(not any(word in account.lower() for word in ("填写", "your_", "example", "placeholder")),
            "config", "请将 api.sub_account_name 的示例文字替换为真实子账号")
    for key in ("timeout_seconds", "max_image_bytes"):
        require(type(api[key]) is int and api[key] > 0, "config", f"api.{key} 必须是正整数")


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
    budget = None
    if bundle is None:
        budget = number("试标/迭代 API 调用次数上限", pipeline["max_requests"], 1, 1_000_000)
    production_budget = number("全量生产 API 调用次数上限", pipeline["production_max_requests"], 1, 1_000_000)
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
    print("调用上限按本次进程计数，包含质检和重试；续跑会重新计数。")
    if not yes_no("确认使用华为 API 发送图片及文本并开始运行？", False):
        print("已取消。")
        return 0
    for command in commands:
        code = run_cli(["--config", config, *command])
        if code:
            print(f"阶段停止，退出码 {code}。请检查日志和输出，修复后按相同选项续跑。")
            return code
    print(f"运行完成。全量结果：{output / 'production'}\n浏览报告：{output / 'production' / 'viewer.html'}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="华为标注管线交互启动")
    default_config = "configs/settings.local.json" if (PROJECT / "configs/settings.local.json").exists() else "configs/settings.json"
    parser.add_argument("--config", default=default_config)
    args = parser.parse_args(argv)
    try:
        return launch(args.config)
    except (EOFError, KeyboardInterrupt):
        print("\n交互已中止。")
        return 130
    except (Invalid, OSError, ValueError, TypeError) as exc:
        print(f"启动检查失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
