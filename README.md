# Huawei Multimodal Annotation Pipeline

多语种图片到中文的四阶段自动标注管线。项目只调用华为 `hm_aigc` 接口，固定使用 `gpt-6.1-sol`。适用于任意安装了 Python 3 和公司 `hmwrangler` 模块的 Linux 服务器。

- GitHub：`https://github.com/hitmhj/huawei_261128`
- 模型：`gpt-6.1-sol`
- 统一入口：`scripts/run.sh`
- 运行方式：直接执行 Python
- 手把手教程：[MANUAL.md](MANUAL.md)

## 1. 功能

管线依次生成：

1. `metadata.jsonl`：图片语言和目标领域。
2. `macro_blocks.jsonl`：按阅读顺序切分的双语粗块。
3. `propositions.jsonl`：原子命题、摘要必保分类和 1–5 重要度评分。
4. `additional_info.jsonl`：面向解读和问答的图外补充。

每个阶段都有结构门禁；粗块和命题阶段还会调用模型质检。样本之间支持多线程，阶段和样本都支持断点续跑。每次运行最后生成单文件 `viewer.html`，展示原图、标注、模型和 Prompt。

## 2. Linux 准备

### 2.1 克隆代码

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/hitmhj/huawei_261128.git
cd huawei_261128
```

### 2.2 Python 与华为模块

要求 `python3` 可从 `PATH` 找到，并且该环境能执行：

```bash
python3 -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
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
| `scoring.json` | 摘要二分类、重要度量表、红线标签 |
| `taxonomy.json` | 6 大类、16 个子领域 |

### 3.1 `configs/settings.json`

运行前只修改 `sub_account_name`。默认模型已经设置为 `gpt-6.1-sol`：

```json
{
  "version": 1,
  "pipeline": {
    "image_dir": "images",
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
    "max_requests": 96,
    "production_max_requests": 10000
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

默认目录是项目内 `images/`。支持任意层级嵌套：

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
STAGE metadata PROGRESS 12/120 | status=accepted | sample=scene/menu_01.jpg | elapsed=8.42s
STAGE metadata PROGRESS 13/120 | status=failed | sample=document/report_03.png | elapsed=3.17s | code=truncated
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
└── README.md
```

## 10. 常见问题

### `hmwrangler is not available`

当前 `python3` 环境无法导入公司模块。检查：

```bash
which python3
python3 -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

### `api.sub_account_name must be configured`

编辑 `configs/settings.json` 的 `sub_account_name`。

### `no supported images found recursively`

确认 `--images` 指向项目内存在的目录，且图片扩展名受支持。

### HTML 中图片缺失

保持 `output/RUN_NAME` 和图片根目录的相对位置，或使用 `viewer --images` 重新指定。
