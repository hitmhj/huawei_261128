"""Check the selected interpreter and Huawei SDK without a model request."""
import importlib
import sys


def load_sdk():
    try:
        importlib.import_module("hmwrangler_init")
        module = importlib.import_module("hmwrangler")
    except Exception as exc:
        raise RuntimeError(f"华为 SDK 导入失败（{type(exc).__name__}），请按内部说明准备当前 Python 环境") from None
    sdk = getattr(module, "hm_aigc", None)
    if not callable(getattr(sdk, "aigc_managed", None)):
        raise RuntimeError("华为 SDK 缺少可调用的 hm_aigc.aigc_managed 接口")
    return sdk


def main():
    print(f"Python：{sys.executable}\n版本：{sys.version.split()[0]}\n环境目录：{sys.prefix}")
    if sys.version_info < (3, 10):
        print("环境检查失败：需要 Python 3.10 或以上。", file=sys.stderr)
        return 1
    try:
        load_sdk()
    except RuntimeError as exc:
        print(f"环境检查失败：{exc}", file=sys.stderr)
        return 1
    print("环境检查通过，华为 SDK 及 aigc_managed 接口可用。模型请求需在正式运行时验证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
