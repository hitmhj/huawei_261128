# Huawei Multimodal Annotation Pipeline

多语种图片到中文的四阶段自动标注管线。项目只调用华为 `hm_aigc` 接口，固定使用 `gpt-6.1-sol`。适用于任意安装了 Python 3.10 或以上和公司 `hmwrangler` 模块的 Linux 服务器。

全部阶段的完整初始 Prompt、纠错规则和评分量表见 [标注 Prompt 与评分量表](PROMPTS_AND_SCORING.md)。

- GitHub：`https://github.com/hitmhj/huawei_261128`
- 模型：`gpt-6.1-sol`
- 统一入口：`scripts/run.sh`
- 运行方式：直接执行 Python
- 手把手教程：[MANUAL.md](MANUAL.md)


## 统一交互入口

```bash
bash start.sh
```

入口首先询问“是否从已有检查点导出 HTML/TXT 展示报告？”，接着询问“是否收集已有阶段产物到 submission 提交包？”。两项都回车或 n 时进入标注向导；第一项选 y 进入展示报告向导，第二项选 y 进入提交包收集。

标注向导不再询问 API 调用次数上限，始终以不限制运行（内部传递 `--max-requests 0` 与 `--production-max-requests 0`）。配置中的 `max_requests` 和 `production_max_requests` 仅在命令行模式下生效，可填写 `null` 或 `0` 表示不限制，也可以按需设置有限上限。

展示报告向导会询问检查点目录、图片根目录、HTML/TXT 后缀、输出位置、三阶段/四阶段完整筛选及定时更新间隔。默认筛选元数据、粗块和原子命题均已通过的图片，额外信息完成时一并展示。报告保存标注文字，通过相对路径读取原图。TXT 后缀便于平台复制下载，本机可用 VS Code 另存为 HTML。

例如图片目录选择 `image/261202` 时，报告默认保存在 `image/261202/checkpoint_preview.txt`，本机保存为 `261202/checkpoint_preview.html`，与各数据集文件夹同级。定时更新填 15 表示每 15 秒读取检查点并更新展示文件，填 0 表示导出一次。

可以直接进入报告向导。

```bash
bash start.sh --interactive --action export
```

根目录同时提供单文件 `export_checkpoints_html.py`，支持命令行导出。

```bash
python export_checkpoints_html.py \
  --run output/261202_0/evolve_01/round_01 \
  --images image/261202 \
  --output image/261202/checkpoint_preview.txt
```

该导出入口读取已有检查点和运行清单，写入独立的展示文件。标注任务可以同时继续运行，展示功能使用 Python 标准库。

### 从已完成的粗块继续

已有运行的元数据和粗块通过门禁后，如果后续配置或 Prompt 改变，旧目录不能直接断点续跑。此时保留旧目录，建立一个新运行目录，并在交互向导中回答：

```text
是否复用另一个旧运行中已通过的元数据和粗块，从原子命题继续？ [y/N]
```

输入 `y`，再指定旧的 `round_01` 等包含 `checkpoints` 的目录。新运行会：

1. 逐张读取旧运行状态为 `accepted` 的元数据和粗块检查点。
2. 在新目录中重建与当前图片指纹匹配的检查点。
3. 跳过元数据和粗块模型调用。
4. 使用当前配置与 Prompt 从原子命题、质检、额外信息和后续流程继续。

旧目录只读，不会被修改。新运行的 `manifest.json` 记录上游复用摘要，便于审计。只有元数据和粗块都已接受且符合当前 Schema 的图片会继承，其余图片从头处理。

希望直接跑到一套完整产物时，可选择不做多轮进化、不使用旧 Prompt 包，并选择复用上游。程序会先完成小批试标，再使用该批 Prompt 包执行全量生产。源图片、阶段完整性和运行目录必须与旧运行对应。

## submission 提交包

`collect_submission.py` 把一次运行的各阶段产物复制到与 `output` 并列的 `submission/` 文件夹，并生成展示页面和说明文件。

```bash
python collect_submission.py                              # 使用本次运行目录，优先 production
python collect_submission.py --run output/evolve_01/production
python collect_submission.py --require-additional          # 要求四阶段完整
bash start.sh --interactive --action submission           # 交互入口直接进入
```

收集内容：

| 文件 | 内容 |
| --- | --- |
| `metadata.jsonl`、`macro_blocks.jsonl`、`propositions.jsonl`、`additional_info.jsonl` | 四个阶段的产物 |
| `manifest.json`、`summary.json` | 运行清单与各阶段统计 |
| `checkpoint_preview.html` | 展示页面：内嵌阶段产物文本，图片按相对路径加载，不内嵌图片 |
| `readme.md` | 说明来源目录、模型与版本、筛选条件、样本数、字段含义与重新生成命令 |

收集时不需要选择运行目录，程序使用配置的本次运行目录（存在 `production/` 时优先），并打印实际来源。缺少 `manifest.json` 或前三个阶段 JSONL 时直接报错，不生成半成品。`submission/` 属于生成物，已在 `.gitignore` 中忽略。

## 原文与视觉事实的来源规则

粗块的 `src` 逐字保留原图文字及原语种，`tgt` 为对应中文，`ps` 保存中文视觉描述。纯视觉粗块的 `src/tgt` 均为空。

文字命题的 `src` 使用上游粗块原文摘录，每一非空行对应连续原文片段，至少一行来自当前主块。跨块限定用换行连接原文片段。程序检查来源，避免将韩文替换为英文解释或把视觉描述写入原文。实际出现在图中的英文品牌、型号和多语种文字可以正常保留。

视觉命题的 `src` 为空字符串，`tgt` 保存受主块 `ps` 支持的中文视觉事实，页面显示为“视觉事实”。原子命题 JSON 字段保持现有结构。

## 整图摘要与译文保真

元数据阶段新增 `summary` 字段：标注模型直接对整张图片生成一段中文摘要，2 到 5 句，不换行、不加标题或前后缀。程序校验其为非空单段文字，且不以“摘要”之类标签开头。原子命题不再输出摘要必保二分类。

摘要另有独立质检阶段 `summary_review`（使用 `judge_model`）：只审查摘要是否编造了原图无法支持的额外信息，有问题时带反馈重新生成元数据并再次质检，轮数与 `max_retries` 一致。措辞、句数、标点和完整度不在质检范围内。

粗块与原子命题的译文新增保真门禁：`tgt` 只能包含译文本身，不得添加“对应的译文是：”“译文：”“翻译：”等引导语或解释；`src` 末尾没有句末标点时，`tgt` 末尾也不得添加句号、感叹号、问号或分号。违反时按 `translation_extra` 或 `translation_punctuation` 返工。粗块质检与命题质检同样把这两类问题作为 error 或 `translation` 问题退回。纯视觉命题（`src` 为空）不受标点门禁约束。

本版 Prompt 控制版本为 4，量表版本为 2，冻结包版本为 10。升级来源规则后，使用新的输出目录重新试标并生成 Prompt 包。已有 JSON 可以继续用检查点展示入口查看，新规则产生的标注与旧包通过版本和配置指纹区分。粗块转写是否忠于原图仍由视觉质检核验。

## Linux 交互式启动

```bash
git clone https://github.com/hitmhj/huawei_261128.git
cd huawei_261128
mkdir -p image/my_dataset
# 将图片数据集目录复制到 image/，编辑下面的配置
vi configs/settings.json
bash start.sh
```

已有副本用 `git pull --ff-only` 更新。运行环境需要 Python 3.10 或以上，以及公司内部提供的 `hmwrangler_init` 和 `hmwrangler`。SDK 安装与账号授权由目标机器的华为环境提供。已有可用 Python 环境时直接复用，启动脚本使用当前解释器。`bash start.sh --check-env` 可单独检查解释器版本、SDK 导入和接口是否存在。

填写 `api.sub_account_name`，按需修改 `pipeline.min_pass_rate`、`image_dir` 和运行预算。交互入口和命令行入口默认统一读取 `configs/settings.json`。交互中调整的选项只对本次生效。详细交互说明及故障处理见 [MANUAL.md](MANUAL.md)。

`bash start.sh` 会逐项确认图片目录、输出目录、循环迭代、并发、重试、试标数量、通过率和调用预算，并在运行前展示实际命令。按回车采用提示中的默认值，最后的执行确认默认取消。已有输出会询问是否续跑。启动前还会询问“是否生成 HTML 可视化报告？[Y/n]”，默认生成，选择 n 会跳过本次试标、各轮迭代和全量生产的 HTML 生成。JSONL、日志和检查点照常保存。

选择循环迭代时，按原有 `evolve` 机制验证候选，达到通过率阈值后全量生产。选择不循环时，可选已有 Prompt 包直接生产，也可先做一次 `seed` 再 `produce`。单次试标失败时流程停止。四阶段全量产物统一位于 `output/<运行名>/production/`。

配置中的 `min_pass_rate` 为整图完成全部四阶段及质检的比例，取值大于 0 且不超过 1。它控制循环迭代的候选晋级。所有样本仍接受原有结构和语义质检。循环至少需要 4 张图、两批验证，达到轮数、数据或预算上限且未达标时停止。

自定义解释器与显式配置可这样启动。

```bash
PYTHON_BIN=/path/to/env/bin/python bash start.sh
bash start.sh --interactive --config configs/settings.json
```

原有带参数命令继续使用命令行模式。命令行模式通过 `--config` 显式指定本机配置。

```bash
bash start.sh --config configs/settings.json --mode evolve --images image/my_dataset --out batch_01 --allow-api
```

配置中的 `max_requests: null` 或 `0` 表示试标/迭代 API 调用次数不限制。`production_max_requests` 也支持 `null` 或 `0`，按需设置全量生产上限。交互向导不再询问上限，始终以 `--max-requests 0` 和 `--production-max-requests 0` 运行；命令行参数 `--max-requests 0` 或 `--production-max-requests 0` 同样表示不限制。默认试标/迭代和全量生产均不限调用次数。有限的 API 调用上限包含标注、质检和重试。调用次数按每次进程计数，续跑会重新计数。修改调用次数上限后可以沿用原输出目录续跑，报告中的 `limit: null` 表示不限制，`used` 仍记录已用次数。修改图片、模型、Prompt、量表、运行模式或阈值时应选新运行目录。一次运行目录同时只启动一个进程。

## 1. 功能

管线依次生成：

1. `metadata.jsonl`：图片语言、目标领域和整图中文摘要。
2. `macro_blocks.jsonl`：按阅读顺序切分的双语粗块。
3. `propositions.jsonl`：原子命题、1–5 重要度评分和红线标签。
4. `additional_info.jsonl`：面向解读和问答的图外补充。

每个阶段都有结构门禁；粗块和命题阶段还会调用模型质检。样本之间支持多线程，阶段和样本都支持断点续跑。选择生成 HTML 时，每次运行最后生成单文件 `viewer.html`，展示原图、标注、模型和 Prompt。

## 2. Linux 准备

### 2.1 克隆代码

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/hitmhj/huawei_261128.git
cd huawei_261128
```

### 2.2 Python 与华为模块

使用服务器现有 Python 环境，版本须为 3.10 或以上。启动脚本优先使用 `python`，找不到时使用 `python3`。可以执行以下环境检查。

```bash
bash start.sh --check-env
```

也可以在同一解释器中检查 SDK：

```bash
python -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

如果失败，先由内部环境提供 `hmwrangler` 和 `hmwrangler_init`，或把其所在目录加入 `PYTHONPATH`。

### 2.3 检查代码

```bash
python3 -m compileall -q huawei_annotator
python3 -m unittest discover -s tests -v
bash -n scripts/run.sh
```

## 3. 配置文件

所有控制文件位于 `configs/`：

| 文件 | 作用 |
| --- | --- |
| `settings.json` | 图片目录、输出目录、线程、预算、模型和华为账号 |
| `prompts.json` | 四阶段标注、质检、返工和纠错规则 Prompt |
| `scoring.json` | 重要度量表、红线标签 |
| `taxonomy.json` | 6 大类、16 个子领域 |

### 3.1 `configs/settings.json`

运行前只修改 `sub_account_name`。默认模型已经设置为 `gpt-6.1-sol`：

```json
{
  "version": 1,
  "pipeline": {
    "image_dir": "image",
    "output_root": "output",
    "run_name": "evolve_01",
    "prompt_bundle": null,
    "lessons": null,
    "workers": 4,
    "max_retries": 2,
    "resume": true,
    "seed": 261128,
    "sample_size": 2,
    "few_shot": 3,
    "max_rounds": 3,
    "min_pass_rate": 1.0,
    "max_requests": null,
    "production_max_requests": null
  },
  "api": {
    "model": "gpt-6.1-sol",
    "judge_model": "gpt-6.1-sol",
    "model_agent": "yibu",
    "sub_account_name": "填写你的华为账号",
    "timeout_seconds": 300,
    "max_image_bytes": 5000000
  }
}
```

### 3.2 其他控制文件

- `prompts.json`：修改 Prompt 后必须使用新输出目录。
- `scoring.json`：修改评分量表后，旧 Prompt 包和旧运行不能混用。
- `taxonomy.json`：修改后应与下游数据需求同步。

查看完整内容：

```bash
cat configs/prompts.json
cat configs/scoring.json
cat configs/taxonomy.json
```

## 4. 放图片

默认目录是项目内 `image/`。旧版的 `images/` 仍可通过配置或 `--images` 指定。支持任意层级嵌套：

```text
images/
└── huawei_batch_01/
    ├── scene/menu/menu_01.jpg
    └── document/report/report_01.png
```

支持的格式：

```text
.png .jpg .jpeg .gif .webp
```

无需平铺。`sample_id` 使用相对路径，例如 `scene/menu/menu_01.jpg`。符号链接文件和目录会跳过。

也可以直接指定任意项目内目录：

```bash
bash scripts/run.sh --images images/huawei_batch_01 --allow-api
```

原图目录不会被修改或移动。

## 5. 启动

### 5.1 默认一键运行

```bash
cd ~/projects/huawei_261128
bash scripts/run.sh --allow-api
```

完整流程依次执行小批 Prompt 迭代、候选验证、冻结和全量生产，最终输出到：

```text
output/evolve_01/production/
```

`--allow-api` 表示已确认把图片、Prompt、文本上下文和示例发送给华为模型服务。

### 5.2 指定图片和输出

```bash
bash scripts/run.sh \
  --images images/huawei_batch_01 \
  --out huawei_run_01 \
  --allow-api
```

### 5.3 分步模式

```bash
bash scripts/run.sh --mode seed --sample-size 12 --out seed_01 --allow-api

bash scripts/run.sh --mode produce \
  --prompt-bundle output/seed_01/prompt_bundle.json \
  --out full_01 --allow-api
```

## 6. 华为 API 调用

唯一调用文件是 `huawei_annotator/api_client.py`。请求结构与给定示例一致：

```python
response = hm_aigc.aigc_managed(
    model_agent="yibu",
    req_data={
        "model": "gpt-6.1-sol",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_and_json},
                {"type": "image_url", "image_url": {"url": image_data_url}},
            ],
        }],
    },
    sub_account_name=sub_account_name,
    model="gpt-6.1-sol",
    timeout=300,
)
```

元数据、粗块、命题、质检和返工请求会发送原图；额外信息阶段只发送已通过门禁的文本。请求中不包含文件名或磁盘路径。

## 7. 输出与 HTML

交互启动时按提示选择是否生成 HTML。命令行运行 `seed`、`evolve` 或 `produce` 时，可加 `--no-html` 跳过自动生成。HTML 选项可在续跑时调整。

已有结果可以使用以下命令补生成 HTML，路径按实际运行目录填写。

```bash
bash start.sh --mode viewer --run demo_01/production
```


```text
output/RUN_NAME/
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
├── progress.log
├── checkpoints/
└── production/
```

查看 HTML：

```bash
xdg-open output/evolve_01/production/viewer.html
```

重新生成：

```bash
bash scripts/run.sh --mode viewer --run output/evolve_01/production
```

图片目录移动后：

```bash
bash scripts/run.sh \
  --mode viewer \
  --run output/evolve_01/production \
  --images /new/path/to/images
```

启动后终端会实时显示每张图片的进度，例如：

```text
阶段 元数据 进度 12/120 | 状态=通过 | 样本=scene/menu_01.jpg | 耗时=8.42秒
阶段 元数据 进度 13/120 | 状态=失败 | 样本=document/report_03.png | 耗时=3.17秒 | 错误码=truncated
```

相同内容会写入 `output/RUN_NAME/progress.log`。阶段结束时的汇总包含 accepted、failed、blocked、reused、resumed、skipped 数量；结构事件仍保存在 `events.jsonl`。

## 8. 断点续跑

重复执行相同命令：

```bash
bash scripts/run.sh \
  --images images/huawei_batch_01 \
  --out huawei_run_01 \
  --allow-api
```

已通过的阶段不会重新请求；失败阶段会从检查点继续。图片、Prompt、模型或量表变化后应使用新的 `--out`。

## 9. 项目结构

```text
huawei_261128/
├── configs/
├── huawei_annotator/
│   ├── __main__.py
│   ├── api_client.py
│   ├── bundle.py
│   ├── checkpoints.py
│   ├── config.py
│   ├── evolution.py
│   ├── model.py
│   ├── pipeline.py
│   ├── prompts.py
│   ├── schema.py
│   └── viewer.py
├── scripts/
│   └── run.sh
├── tests/
├── image/                  # 预置图片目录（仅 .gitkeep）
├── images/                 # 旧版图片目录（仅 .gitkeep）
├── output/                 # 预置输出目录（仅 .gitkeep）
├── submission/             # 预置提交包目录（仅 .gitkeep）
├── collect_submission.py
├── export_checkpoints_html.py
└── README.md
```

`image/`、`images/`、`output/`、`submission/` 已随仓库预置，克隆后即可直接使用；目录内的实际内容仍被 `.gitignore` 忽略，不会入库。

## 10. 常见问题

### `hmwrangler is not available`

当前 `python3` 环境无法导入公司模块。检查：

```bash
which python3
python -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

### `api.sub_account_name must be configured`

编辑 `configs/settings.json` 的 `sub_account_name`。

### `no supported images found recursively`

确认 `--images` 指向项目内存在的目录，且图片扩展名受支持。

### HTML 中图片缺失

保持 `output/RUN_NAME` 和图片根目录的相对位置，或使用 `viewer --images` 重新指定。
