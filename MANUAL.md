# 标注使用手册

本文给出从零开始的完整操作流程。推荐先小批试标注，人工检查通过后再全量生产。

## 1. 当前版本

- 模型：`gpt-6.1-sol`
- 接口：华为 `hm_aigc.aigc_managed()`
- 启动方式：Linux 下执行一个 Shell 入口
- 输入：任意嵌套目录中的图片
- 输出：四份 JSONL、检查点、Prompt 包和 `viewer.html`

推荐流程：

```text
放图片
  → 小批 seed
  → 打开 HTML 人工检查
  → 确认 Prompt 包
  → 全量 produce
  → 再次检查 HTML
```

## 2. 获取代码

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/hitmhj/huawei_261128.git
cd huawei_261128
```

## 3. 检查 Python 和华为模块

确认启动时使用的就是正确的 `python3`：

```bash
which python3
python3 --version
```

确认华为模块可导入：

```bash
python3 -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

必须输出：

```text
OK
```

如果失败，先让运行环境提供 `hmwrangler` 和 `hmwrangler_init`，或把模块所在目录加入 `PYTHONPATH`。

## 4. 放图片

在项目下建立图片目录：

```bash
mkdir -p images/huawei_batch_01
```

把图片放进去。目录可以多层嵌套：

```text
images/huawei_batch_01/
├── scene/menu/menu_01.jpg
├── scene/notice/notice_01.png
├── document/report/report_01.png
└── chart/sales/sales_01.webp
```

支持：

```text
.png .jpg .jpeg .gif .webp
```

`sample_id` 会保留相对路径，例如：

```text
scene/menu/menu_01.jpg
document/report/report_01.png
```

不需要把图片改成平铺结构，也不会修改原图目录。

## 5. 填写华为账号

打开配置：

```bash
nano configs/settings.json
```

只需要修改：

```json
"sub_account_name": "填写你的华为账号"
```

模型应保持：

```json
"model": "gpt-6.1-sol",
"judge_model": "gpt-6.1-sol"
```

华为模块代理应保持：

```json
"model_agent": "yibu"
```

## 6. 第一次小批试标注

下面的命令会从图片目录中抽取 12 张图片试标注，并生成冻结的 Prompt 包。

```bash
bash scripts/run.sh \
  --mode seed \
  --images images/huawei_batch_01 \
  --out pilot_01 \
  --sample-size 12 \
  --few-shot 3 \
  --allow-api
```

参数说明：

| 参数 | 含义 |
| --- | --- |
| `--mode seed` | 小批试标注并冻结 Prompt |
| `--images` | 图片根目录 |
| `--out pilot_01` | 输出到 `output/pilot_01/` |
| `--sample-size 12` | 随机抽取 12 张图片 |
| `--few-shot 3` | 每个阶段最多选择 3 个示例 |
| `--allow-api` | 确认允许把图片和文本发送给华为模型服务 |

运行结束后，关键文件是：

```text
output/pilot_01/summary.json
output/pilot_01/failures.jsonl
output/pilot_01/viewer.html
output/pilot_01/prompt_bundle.json
```

启动后终端会实时显示当前阶段、完成数量、样本相对路径、状态和耗时。例如：

```text
STAGE metadata PROGRESS 1/12 | status=accepted | sample=scene/menu_01.jpg | elapsed=6.18s
STAGE metadata PROGRESS 2/12 | status=failed | sample=document/report_02.png | elapsed=2.75s | code=truncated
STAGE metadata END | elapsed=21.44s | accepted=11 | failed=1 | blocked=0 | reused=0 | resumed=0 | skipped=0
```

状态含义：

| 状态 | 含义 |
| --- | --- |
| `accepted` | 新生成并通过当前阶段门禁 |
| `failed` | 当前阶段请求或校验失败 |
| `blocked` | 前序阶段没有通过 |
| `resumed` | 从检查点恢复了已完成阶段 |
| `reused` | 复用了已通过的小批结果 |
| `skipped` | 终止性失败，本次不再请求 |

终端日志同时写入 `output/pilot_01/progress.log`，可以持续观察：

```bash
tail -f output/pilot_01/progress.log
```

逐事件错误和返工原因在：

```text
output/pilot_01/events.jsonl
output/pilot_01/failures.jsonl
output/pilot_01/macro_diagnostics.jsonl
```

## 7. 人工检查试标注

查看数量：

```bash
cat output/pilot_01/summary.json
```

没有失败时，`failures.jsonl` 应为空。

打开 HTML：

```bash
xdg-open output/pilot_01/viewer.html
```

重点检查：

1. 原图是否显示正确。
2. 粗块是否遗漏标题、脚注、单位或图例。
3. 原子命题是否过度拆分或遗漏限定条件。
4. `summary_required` 是否符合摘要需求。
5. `interp_score` 是否符合 1–5 分量表。
6. 红线标签是否正确。
7. 模型和 Prompt 是否符合预期。

如果标注质量不通过，先修改 `configs/prompts.json`，再使用新的输出名重新试标注：

```bash
bash scripts/run.sh \
  --mode seed \
  --images images/huawei_batch_01 \
  --out pilot_02 \
  --sample-size 12 \
  --allow-api
```

不要覆盖 `pilot_01`，否则新旧标准容易混在一起。

## 8. 全量生产

确认 `output/pilot_01/prompt_bundle.json` 可用后，执行：

```bash
bash scripts/run.sh \
  --mode produce \
  --images images/huawei_batch_01 \
  --prompt-bundle output/pilot_01/prompt_bundle.json \
  --out full_01 \
  --allow-api
```

处理内容：

- 使用 `pilot_01/prompt_bundle.json` 中冻结的 Prompt、Few-shot 和评分量表。
- 对 `images/huawei_batch_01` 下的全部图片执行四阶段标注。
- 每次运行使用独立输出目录。

最终数据：

```text
output/full_01/
├── metadata.jsonl
├── macro_blocks.jsonl
├── propositions.jsonl
├── additional_info.jsonl
├── manifest.json
├── summary.json
├── events.jsonl
├── failures.jsonl
├── macro_diagnostics.jsonl
├── run_context.json
├── viewer.html
├── viewer_manifest.json
└── checkpoints/
```

打开全量审阅页：

```bash
xdg-open output/full_01/viewer.html
```

## 9. 自动一体化流程

如果不需要人工暂停点，可以只执行：

```bash
bash scripts/run.sh \
  --images images/huawei_batch_01 \
  --out evolve_01 \
  --allow-api
```

该流程会：

```text
小批迭代
→ 另一小批验证
→ 达到 min_pass_rate
→ 冻结 Prompt
→ 自动全量
```

全量结果位于：

```text
output/evolve_01/production/
```

推荐正式数据仍然使用前面的 `seed` + 人工检查 + `produce` 流程。

## 10. 断点续跑

使用完全相同的命令即可：

```bash
bash scripts/run.sh \
  --mode produce \
  --images images/huawei_batch_01 \
  --prompt-bundle output/pilot_01/prompt_bundle.json \
  --out full_01 \
  --allow-api
```

已经通过并写入检查点的阶段不会重新请求。图片、Prompt、模型或量表发生变化后，需要使用新的 `--out`。

## 11. 关键配置说明

### `version`

配置文件格式版本。当前固定为 `1`。只有配置结构发生变化时才需要升级。

### `prompt_bundle`

`produce` 模式的默认 Prompt 包路径。保持 `null` 时，通过命令行的 `--prompt-bundle` 指定。

### `lessons`

上一轮 `lessons.json` 路径，用于继承错误类别和纠错规则。第一次保持 `null`。

### `min_pass_rate`

自动 `evolve` 模式的候选通过门槛。`1.0` 表示验证小批中的每张图片都必须完整通过。

## 12. 输出数据

### `metadata.jsonl`

```text
语言、目标语言和领域分类
```

### `macro_blocks.jsonl`

```text
按视觉功能分区的双语粗块
```

### `propositions.jsonl`

```text
原子命题、摘要必保分类、1–5 重要度和红线标签
```

### `additional_info.jsonl`

```text
图外补充信息
```

## 13. 重新生成 HTML

如果只移动了输出目录：

```bash
bash scripts/run.sh \
  --mode viewer \
  --run output/full_01
```

如果图片根目录也移动了：

```bash
bash scripts/run.sh \
  --mode viewer \
  --run output/full_01 \
  --images /new/path/to/images
```

HTML 通过相对路径读取原图，因此移动输出目录后应同步调整图片路径。

## 14. 离线检查

```bash
python3 -m compileall -q huawei_annotator
python3 -m unittest discover -s tests -v
bash -n scripts/run.sh
```

结构校验已有运行：

```bash
bash scripts/run.sh \
  --mode validate \
  --run output/full_01
```

## 15. 常见错误

### `hmwrangler is not available`

当前 `python3` 无法导入公司模块：

```bash
which python3
python3 -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

### `sub_account_name must be configured`

填写 `configs/settings.json` 的 `sub_account_name`。

### `no supported images found recursively`

检查图片目录和扩展名。

### `run directory exists`

该 `--out` 已存在。续跑就使用相同参数；做新实验就换新的 `--out`。

### HTML 中图片缺失

保持输出目录和图片根目录的相对位置，或者用 `--images` 重新指定。
