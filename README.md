# Huawei Multimodal Annotation Pipeline

多语种图片到中文的四阶段自动标注管线，可在任意 Linux 环境中直接运行，也可通过 Slurm 提交。项目提供元数据标注、粗块双语底稿、原子命题与评分、额外信息、模型质检、Prompt 小批迭代、Few-shot 固化、并发处理和断点续跑。

- GitHub：`https://github.com/hitmhj/huawei_261128`
- 推荐 Linux 目录：`~/projects/huawei_261128`
- 统一启动入口：`scripts/run.sh`
- 当前 Prompt 包版本：V7
- 当前断点格式版本：V1
- 调度方式：`scheduler=slurm` 自动提交 Slurm；`scheduler=direct` 在普通 Linux 直接运行

本文既是用法教程，也是后续维护项目的交接说明。日常修改通常只涉及 `configs/`；修改代码前请先阅读“文件职责”和“处理流程”。

## 目录

1. [适用场景与能力边界](#1-适用场景与能力边界)
2. [五分钟启动教程](#2-五分钟启动教程)
3. [项目文件结构](#3-项目文件结构)
4. [各文件用来做什么](#4-各文件用来做什么)
5. [输入、输出与数据 Schema](#5-输入输出与数据-schema)
6. [四阶段处理与质检流程](#6-四阶段处理与质检流程)
7. [Prompt 如何迭代更新](#7-prompt-如何迭代更新)
8. [配置参数说明](#8-配置参数说明)
9. [多线程与断点续跑](#9-多线程与断点续跑)
10. [统一 API 接入方式](#10-统一-api-接入方式)
11. [常用命令与参数](#11-常用命令与参数)
12. [输出目录详解](#12-输出目录详解)
13. [离线测试与验收](#13-离线测试与验收)
14. [常见问题排查](#14-常见问题排查)
15. [安全、维护与版本迁移](#15-安全维护与版本迁移)

## 1. 适用场景与能力边界

### 1.1 适用场景

本项目适合把一批包含文字、表格、图表或专业图示的多语种图片，加工成可支持以下任务的数据：

- 图片文字识别与中译。
- 图片摘要与关键要点抽取。
- 面向图片理解的中文解读和问答。
- 对数值、单位、实体、否定和逻辑错误进行重点评测。
- 使用统一 Prompt 和量表进行可复现的批量标注。

### 1.2 核心设计

- **分阶段传递**：元数据 → 粗块 → 原子命题 → 额外信息，前序输出是后序输入。
- **硬性格式门禁**：不合法 JSON、错误字段、非法评分、重复 ID、断开的父子引用均不能发布。
- **模型语义门禁**：独立检查粗块是否有图像证据、命题是否遗漏核心内容或加入无依据解释。
- **受控 Prompt 迭代**：只累计程序认识的错误类别，不把模型自由文本直接写成永久指令。
- **一次冻结、一致生产**：全量生产开始后不再改变 Prompt，避免同一批数据使用不同标准。
- **可恢复执行**：样本的每个阶段都有独立检查点，任务中断后可以继续而不是从头生成。

### 1.3 不应误解为

- 模型门禁不等同于人工金标，不能证明 OCR、翻译和图外补充完全正确。
- `min_pass_rate` 是通过自动流程的样本比例，不是人工准确率。
- `additional_info` 由模型补充，不表示调用过检索，也不天然具有外部事实可靠性。
- 评分量表中的三个评估方面用于形成一个 `interp_score`，不是三个独立输出分数。
- 默认 API 实现是公司 `hm_aigc` 封装；运行环境中需提供 `hmwrangler`/`hmwrangler_init`。

## 2. 五分钟启动教程

### 2.1 获取代码

在目标 Linux 机器上克隆到任意目录：

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/hitmhj/huawei_261128.git
cd huawei_261128
git status --short
```

脚本会根据自身位置推导项目根目录，不再要求固定安装路径。

### 2.2 配置 Linux 运行环境

复制或激活目标 Linux 上的 Conda 环境，然后编辑 `configs/settings.json`：

```json
{
  "slurm": {
    "scheduler": "direct",
    "conda_env": "/opt/conda/envs/huawei",
    "conda_sh": "/opt/conda/etc/profile.d/conda.sh",
    "partition": "compute",
    "cpus": 2,
    "memory": "4G",
    "time": "02:00:00"
  }
}
```

- `scheduler=direct`：普通 Linux 服务器直接运行 Python，不要求 Slurm。
- `scheduler=slurm`：`scripts/run.sh` 自动提交 `sbatch`；在计算节点内部则直接执行 Python。
- `conda_env`：环境根目录，脚本执行 `<conda_env>/bin/python`。
- `conda_sh`：Conda 初始化脚本，用于 Slurm 计算节点激活环境。

检查：

```bash
/opt/conda/envs/huawei/bin/python -B -m huawei_annotator --help
bash -n scripts/run.sh scripts/annotate.sbatch
```

离线管线主要使用 Python 标准库；默认 `hm_aigc` 还需要环境中提供 `hmwrangler` 和 `hmwrangler_init`。
### 2.3 准备输入图片

默认放在项目内 `images/`。目录可以任意嵌套，程序会递归查找所有图片，不会改动原目录结构。支持：

```text
.png .jpg .jpeg .gif .webp
```

符号链接文件和符号链接目录会跳过，避免循环扫描或越界读取。也可以使用其他项目内目录：

```bash
bash scripts/run.sh --mode evolve --images dataset/batch_01 --out trial_01 --allow-api
```

`sample_id` 是图片相对于图片根目录的 POSIX 路径。例如：

```text
images/scene/menu/photo_01.jpg  →  scene/menu/photo_01.jpg
```

完整路径由 `manifest.json` 中的 `config.images` 与 `sample_id` 拼接得到。检查点文件名使用 `sample_id` 的摘要，不会在检查点目录中直接创建多层子目录。模型请求仍然不会收到文件名或磁盘路径。
### 2.4 配置模型与账号

编辑 `configs/settings.json`：

```json
{
  "provider": "hm_aigc",
  "model": "gpt-5.6-sol",
  "judge_model": "gpt-5.6-sol",
  "model_agent": "yibu",
  "sub_account_name": "填写你的账号名",
  "timeout_seconds": 300.0
}
```

`sub_account_name` 是 `hm_aigc.aigc_managed()` 的账号参数，写在统一配置文件中，不需要写进源码或命令行。`hmwrangler` 负责其内部鉴权；本项目不会把账号凭据、请求体或完整图片写入日志。

目标 Linux 环境需能导入 `hmwrangler`；可由提供模块的团队安装到该 Conda 环境，或按内部方式配置 `PYTHONPATH`。只有 `provider=hm_aigc` 时会延迟导入该模块，缺失时会给出明确错误。

仍然兼容 `provider=openai_compatible`。该模式继续从 `api_key_env` 或受保护的 `api_key_file` 读取密钥，要求目录 `0700`、文件 `0600`。
### 2.5 先检查，再提交

```bash
bash scripts/run.sh --dry-run --mode evolve \
  --images images --out evolve_01 --allow-api
```

确认调度方式、输入目录和运行目录后，去掉 `--dry-run`。`scheduler=slurm` 会显示 `sbatch`，`scheduler=direct` 会显示 Python 命令：

```bash
bash scripts/run.sh --mode evolve \
  --images images --out evolve_01 --allow-api
```

`--allow-api` 是显式授权：表示已允许图片、文本上下文和 Few-shot 示例发送到配置的模型服务，并接受相应费用。

### 2.6 查看任务和结果

```bash
# scheduler=slurm 时查看队列；direct 模式无需此步
squeue --me
ls output/evolve_01
cat output/evolve_01/evolution.json
cat output/evolve_01/production/summary.json
```

最终四份数据位于：

```text
output/evolve_01/production/metadata.jsonl
output/evolve_01/production/macro_blocks.jsonl
output/evolve_01/production/propositions.jsonl
output/evolve_01/production/additional_info.jsonl
```

任务中断后，使用完全相同的启动命令即可续跑。

## 3. 项目文件结构

以下是应进入版本控制的文件。图片、密钥、日志和运行产物均被 `.gitignore` 排除。

```text
huawei_261128/
├── .gitignore                    # 禁止提交数据、密钥、工具和生成产物
├── README.md                     # 项目操作与维护手册
├── configs/                      # 所有日常控制文件
│   ├── settings.json             # 运行、预算、Slurm、模型和 API 参数
│   ├── prompts.json              # 全部阶段 Prompt 与固定纠错建议
│   ├── scoring.json              # 摘要二分类、重要度量表、红线标签
│   └── taxonomy.json             # 6 大类、16 个领域子类
├── huawei_annotator/             # Python 管线和 API 适配层
│   ├── __init__.py
│   ├── __main__.py               # CLI、参数合并、路径与运行权限检查
│   ├── api_client.py             # 唯一实际网络传输实现
│   ├── bundle.py                 # 经验累计、Few-shot 选择、Prompt 包固化
│   ├── checkpoints.py            # 原子写入、运行清单、断点恢复
│   ├── config.py                 # 控制文件读取与稳定 JSON 编码
│   ├── deepseek.py               # 旧 DeepSeek 接口兼容包装
│   ├── evolution.py              # 多轮抽样、候选验证、冻结与全量生产
│   ├── model.py                  # 通用模型接口、预算和图片编码
│   ├── pipeline.py               # 四阶段处理、审查、返工和并发调度
│   ├── prompts.py                # 从 JSON 构建运行期 Prompt
│   ├── schema.py                 # JSON、字段、评分、ID 和引用硬校验
│   └── viewer.py                 # 单文件 HTML 标注审阅页生成器
├── scripts/
│   ├── run.sh                    # 一键启动、dry-run、离线校验和 Slurm 提交
│   └── annotate.sbatch           # 计算节点环境、日志信息和 Python 入口
└── tests/
    ├── test_deepseek.py          # 统一 API 与线程安全请求预算测试
    ├── test_evolution.py         # Prompt 迭代、全量生产及整轮续跑测试
    ├── test_model.py             # 图片编码和异常输入测试
    ├── test_pipeline.py          # 四阶段门禁、返工、递归路径、恢复与 CLI 测试
    ├── test_schema.py            # 新评分、JSON、唯一性和引用测试
    └── test_viewer.py            # HTML 图片、模型和 Prompt 展示测试
```

以下是本地运行目录，不属于源码：

```text
images/                 # 默认输入图片，不提交
pilot_inputs/           # 小批试验图片，不提交
.secrets/               # 私有凭据，不提交
output/                 # 新版全部运行产物，不提交
outputs/                # 历史 V6 及更早产物，不提交
logs/                   # Slurm 日志，不提交
.tools/                 # 可选的项目内工具，不提交
tests/.offline-*/       # 离线测试临时产物，不提交
output/tests/           # CLI 离线测试产物，不提交
```

## 4. 各文件用来做什么

### 4.1 日常需要修改的文件

| 文件 | 修改目的 | 修改后的注意事项 |
| --- | --- | --- |
| `configs/settings.json` | 模型、endpoint、线程、抽样、预算、Slurm 资源 | 不放密钥；语义参数改变后使用新输出目录 |
| `configs/prompts.json` | 调整标注规则、质检规则、固定纠错建议 | 需要重新 seed/evolve；不可复用旧检查点 |
| `configs/scoring.json` | 调整摘要标准、重要度量表或红线标签 | 会改变 Prompt 包校验，旧 V7 包不能混用不同量表 |
| `configs/taxonomy.json` | 调整领域枚举和说明 | 必须与下游数据使用方同步 |
| `huawei_annotator/api_client.py` | 接入实际模型服务 | 只在这里修改网络协议；使用模拟 HTTP 补充测试 |

### 4.2 核心流程文件

`__main__.py` 负责：

- 解析 `seed / produce / evolve / validate / viewer` 命令。
- 读取 `configs/settings.json`，并让 CLI 参数覆盖默认值。
- 限制配置、输入和输出路径，要求输出位于配置的 output root 下。
- 检查 `--allow-api` 和 `SLURM_JOB_ID`，防止误在登录节点执行真实请求。
- 记录控制文件版本与摘要，保证断点续跑的一致性。

`pipeline.py` 负责：

- 调用四阶段标注与三类模型质检。
- 为命题请求附带量表和对应粗块，原图仅用于参考和消歧。
- 按宏块定向返工，不因一个坏块重写整张图。
- 使用 `ThreadPoolExecutor` 在同一阶段的样本之间并发。

`evolution.py` 负责：

- 对图片进行可复现、不放回的小批抽样。
- 建立候选 Prompt 包并在后续新小批上验证。
- 达标后冻结实际使用的包，再执行一次全量生产。
- 分别管理进化请求预算和生产请求预算。

`bundle.py` 负责：

- 从完整通过四阶段的样本中选择 Few-shot。
- 优先覆盖不同领域大类，再覆盖不同二级子类。
- 把已知错误类别映射为固定纠错建议。
- 固化 V7 Prompt 包及对应评分量表。

### 4.3 基础能力文件

- `checkpoints.py`：写入 manifest、阶段检查点和最终 JSONL；使用临时文件 + `os.replace` 原子替换。
- `schema.py`：所有输出进入下游前的最后一道程序结构检查。
- `model.py`：定义统一模型协议、终止/配置异常、线程安全请求预算和 base64 图片编码。
- `config.py`：从 `configs/` 读取版本化 JSON，并提供排序后的稳定 JSON 用于摘要。
- `prompts.py`：组合基础 Prompt、领域列表和经验回流文本；不包含实际 Prompt 内容。
- `deepseek.py`：兼容旧调用名称，网络请求仍委托 `APIClient`，没有第二套传输逻辑。
- `viewer.py`：把运行目录中的四阶段结果、原图引用、模型信息和实际 Prompt 生成单文件 `viewer.html`。
- `scripts/run.sh`：推荐的人机入口；`annotate.sbatch` 是 Slurm 执行包装。

## 5. 输入、输出与数据 Schema

### 5.1 元数据 `metadata.jsonl`

```json
{"sample_id":"example.jpg","lang":{"src":["en","ja"],"tgt":"zh"},"domain":"Scene/Sign_Notice"}
```

- `lang.src` 为一个或多个去重语言代码。
- 无法识别语言或没有文字时，`und` 只能单独使用。
- `lang.tgt` 固定为 `zh`。`sample_id` 允许使用嵌套相对路径，但不能是绝对路径，也不能包含 `..`、`.` 或反斜线。
- `domain` 必须精确匹配 `taxonomy.json` 的 16 个子类之一。

### 5.2 粗块 `macro_blocks.jsonl`

```json
{"sample_id":"example.jpg","macro_id":"M1","src":"Open at 9.","tgt":"9 点开放。","ps":""}
```

- 按自然阅读顺序或视觉功能分区，程序分配 `M1、M2...`。
- `src/tgt` 必须成对存在。
- 纯视觉块允许 `src/tgt` 都为空，但 `ps` 必须描述关键视觉内容。
- 表格保留行列和表头关系，图表保留轴、图例和对应关系。

### 5.3 原子命题 `propositions.jsonl`

```json
{"sample_id":"example.jpg","macro_id":"M1","pros_id":"P1","src":"Open at 9.","tgt":"9 点开放。","summary_required":true,"interp_score":4,"tags":["Strict_Num","Strict_Unit"]}
```

每条命题只表达一个可独立核对的事实、观点、关系或限定条件：

| 字段 | 类型 | 规则 |
| --- | --- | --- |
| `summary_required` | 严格布尔值 | 是否必须作为摘要必保要点，独立判断 |
| `interp_score` | 严格整数 | 1–5，不能为布尔值、浮点数或字符串 |
| `tags` | 字符串数组 | 零个或多个、不重复的红线标签 |

重要度评分以信息本身的重要程度为主，结合解读关联和剖析价值，不能使用固定分数阈值自动决定 `summary_required`。

红线标签：

| 标签 | 适用错误边界 |
| --- | --- |
| `Strict_Num` | 数值、数字、小数、比例、量级错误会导致严重失真 |
| `Strict_Unit` | 货币、度量衡、存储或时间单位错误会导致严重失真 |
| `Strict_Neg_Logic` | 否定、禁止、例外、因果或转折反转 |
| `Strict_Entity` | 专名、人名地名、型号代码或专业术语错误 |

### 5.4 额外信息 `additional_info.jsonl`

```json
{"sample_id":"example.jpg","macro_id":"M1","pros_id":null,"add_id":"A1","output":"中文背景补充。"}
```

- 优先关联一个具体命题。
- 全图或跨命题补充允许 `pros_id` 为 `null` 或空字符串，发布时统一为 `null`。
- 仍需选一个相关宏块作为锚点。
- 允许整个样本没有任何额外信息，此时文件可以没有该样本的记录。

## 6. 四阶段处理与质检流程

```text
原图
  │
  ▼
[1] metadata：原图 → 语言 + 领域
  │
  ▼
[2] macro_blocks：原图 + metadata → 双语粗块
  │       │
  │       ├─ macro_review：对照原图检查 src/tgt/ps
  │       ├─ transcription_review：独立重读关键文字
  │       └─ macro_repair：只修复有证据问题的宏块并复检
  ▼
[3] propositions：metadata + 对应粗块 + 相关块 + 量表 → 原子命题
  │       │                 原图只作参考和消歧
  │       └─ coverage：检查遗漏和无依据解释，按块返工
  ▼
[4] additional_info：前序已接受文本 → 图外补充
  │
  ▼
JSONL 引用完整性检查 → 发布
```

质检未在重试上限内通过时，该阶段不发布，后续阶段标记为 blocked，其他样本继续执行。独立模型意见也必须满足结构要求；粗块的 `error` 需要精确引用和图像证据，缺少证据时程序会降级处理。

## 7. Prompt 如何迭代更新

### 7.1 三种命令的区别

- `seed`：只跑一次小批生产，选择通过样本并固化 Prompt 包，用于人工诊断或分批操作。
- `evolve`：自动进行多轮小批迭代、候选验证、达标冻结和全量生产，是推荐入口。
- `produce`：只使用已经冻结的 Prompt 包，不进行 Prompt 迭代。

### 7.2 一轮具体做什么

以默认 `sample_size=2` 为例：

```text
基础 Prompt P0 + 历史 lessons（可选）
  │
  ├─ 第 1 轮：批 1 用 P0 标注
  │     ├─ 收集通过样本
  │     ├─ 累计已知错误类别
  │     └─ 生成候选包 P1（纠错规则 + Few-shot + 当前量表）
  │
  ├─ 第 2 轮：批 2 用 P1 标注，验证是否泛化到新图片
  │     ├─ 达标：冻结“本轮实际使用的 P1”
  │     └─ 未达标：累计新错误，扩充 Few-shot 池，生成 P2
  │
  └─ 第 3 轮：继续验证当前候选，直至达标、轮数或预算耗尽
```

只有当某轮使用**已经存在的候选包**且通过率达到 `min_pass_rate`，才进入全量生产。候选包产生的那一轮本身不作为它的泛化验证结果。

### 7.3 更新哪些内容

每次候选更新包含三部分：

1. 从 `configs/prompts.json` 派生的稳定基础指令。
2. 按错误类别追加的固定纠错建议。
3. 从通过样本池选择的文本 Few-shot，以及当前评分量表快照。

不会把模型自由生成的质检理由直接保存为永久 Prompt。模型理由仅用于当次返工或私有诊断，减少提示注入和错误经验累积。

### 7.4 达标后的行为

- 全量生产只使用冻结包，不在生产过程中继续调整 Prompt。
- 最后一个达标小批中已使用冻结包通过且图片未变化的记录可复用。
- 其余图片，包括此前进化轮次抽到的图片，都按冻结包生成。
- 生产中新错误写入 `production/lessons.json`，只供下一次显式开启的新运行使用。
- 旧输出上的续跑不会偷偷继承另一份 Prompt 或量表。

## 8. 配置参数说明

### 8.1 `settings.json`：pipeline

| 参数 | 默认值 | 作用 |
| --- | ---: | --- |
| `image_dir` | `images` | 默认递归扫描的图片根目录 |
| `output_root` | `output` | 所有新版运行产物的根目录 |
| `run_name` | `evolve_01` | CLI 未指定 `--out` 时的运行名 |
| `prompt_bundle` | `null` | `produce` 默认 Prompt 包路径 |
| `lessons` | `null` | 可选历史经验文件 |
| `workers` | `4` | 同阶段样本线程数，范围 1–64 |
| `max_retries` | `2` | 单次结构请求和整图语义返工的额外尝试 |
| `resume` | `true` | 已存在的合法运行目录是否允许续跑 |
| `seed` | `261128` | 可复现随机抽样种子 |
| `sample_size` | `2` | 每轮小批大小；seed 模式为抽样总数 |
| `few_shot` | `3` | 每阶段最多选择的 Few-shot 示例数 |
| `max_rounds` | `3` | evolve 最大轮数 |
| `min_pass_rate` | `1.0` | 候选进入全量生产的最低完成率 |
| `max_requests` | `96` | 本次进程普通/进化请求硬上限，含重试 |
| `production_max_requests` | `10000` | evolve 的生产请求独立上限 |

预算限制的是客户端请求次数，不是金额，也不是跨多次续跑累计的全局账单。需要根据图片数量、每个块请求、审查和返工情况留出余量。

### 8.2 `settings.json`：api

| 参数 | 作用 |
| --- | --- |
| `provider` | `hm_aigc`（公司封装）或 `openai_compatible` |
| `base_url` / `endpoint` | 服务地址和路径，运行时拼接 |
| `model` | 元数据、粗块、命题、返工和额外信息模型 |
| `judge_model` | 粗块审查、转录复核和覆盖质检模型 |
| `model_agent` | `hm_aigc` 的模型代理，默认 `yibu` |
| `sub_account_name` | `hm_aigc` 的账号名，由使用者在配置文件中填写 |
| `api_key_env` | 密钥环境变量名称，不是密钥本身 |
| `api_key_file` | 可选的项目内私有密钥文件 |
| `timeout_seconds` | 单次 API 调用超时；`hm_aigc` 默认 300 秒 |
| `max_tokens` | 单次模型生成的 token 上限 |
| `max_image_bytes` | 单图字节上限，默认 5,000,000 |
| `image_detail` | OpenAI 兼容图片细节参数 |
| `response_format` | 默认 JSON object；可配置为 `null` |
| `extra_body` | 服务特定请求参数 |
| `headers` | 额外非私密 HTTP 头；认证仍由适配层处理 |

### 8.3 `settings.json`：执行与 Slurm

| 参数 | 作用 |
| --- | --- |
| `scheduler` | `direct` 直接运行；`slurm` 自动提交 sbatch |
| `conda_env` | Python 环境根目录 |
| `conda_sh` | Conda 初始化脚本路径 |
| `partition` / `cpus` / `memory` / `time` | Slurm 资源参数 |

`direct` 模式会在当前 Linux 进程直接执行标注，页面和检查点功能相同。`slurm` 模式会读取分区、CPU、内存和时间覆盖 sbatch 参数；共享登录节点上应使用 Slurm，不要让真实批量任务长期占用登录节点。

## 9. 多线程与断点续跑

### 9.1 并发粒度

四个阶段保持全局屏障：元数据阶段处理完成后才进入粗块阶段，以此类推。同一阶段内按样本并发，线程池提交窗口有上限，最终按输入顺序收集和发布。

### 9.2 检查点内容

```text
output/RUN_NAME/
├── manifest.json
└── checkpoints/
    ├── metadata/SAMPLE_HASH.json
    ├── macro_blocks/SAMPLE_HASH.json
    ├── propositions/SAMPLE_HASH.json
    └── additional_info/SAMPLE_HASH.json
```

每个检查点包含运行格式版本、阶段、样本、图片文件属性、上游记录摘要、状态、已校验记录、事件和私有诊断。检查点只通过临时文件原子替换，不会把写了一半的 JSON 当作已完成。

### 9.3 如何续跑

使用相同命令、相同输出目录：

```bash
bash scripts/run.sh --mode evolve --images images --out evolve_01 --allow-api
```

- 已接受阶段直接恢复，不发请求。
- 临时失败阶段可以重新执行。
- 最终拒绝、不可读图片和请求级终止失败不反复重试。
- 上游恢复成功后，旧下游 failed/blocked 检查点自动失效。
- 已提交但未持久化成功的操作不视为完成。

### 9.4 哪些变化允许续跑

允许：线程数、本次进程请求预算。

不允许混用：图片列表或文件属性、模型和 API 参数、Prompt、量表、领域枚举、重试语义、进化轮数/通过率、Prompt 包。上述变化需要新输出目录。

`--fresh` 表示本次要求一个全新目录，不能覆盖已有运行。请求预算会在新进程重新计算，旧进程已产生的费用不会由检查点恢复。

## 10. 统一 API 接入方式

唯一网络与平台适配文件是 `huawei_annotator/api_client.py`。其他代码只依赖：

```python
APIClient.complete(stage, system, payload, image) -> dict
```

### 10.1 `hm_aigc` 模式

默认模式使用公司封装：

```python
result = hm_aigc.aigc_managed(
    model_agent=settings["model_agent"],
    req_data=request_body,
    sub_account_name=settings["sub_account_name"],
    model=model_name,
    timeout=settings["timeout_seconds"],
)
```

请求体使用 OpenAI 风格的 `model` + `messages`。Prompt、JSON 输入和图片放在同一条 user message 中；质检阶段自动使用 `judge_model`。`hmwrangler` 通过延迟导入加载，因此普通离线测试不需要安装它。

`sub_account_name` 为空时会在发请求前报配置错误。不要把账号凭据写入源码、Prompt、README、manifest 或 HTML。

### 10.2 `openai_compatible` 模式

该模式使用 `base_url + endpoint`、Bearer 密钥和 `response_format`。密钥来自 `api_key_env` 或受保护的 `api_key_file`。实际请求头、请求体和完整图片不会写入日志。

### 10.3 接入新平台

1. 在 `configs/settings.json` 配置 provider、模型和平台参数。
2. 保持 `APIClient.complete()` 接口不变，只修改请求构造和 `_request()`。
3. 在 `_response_text()` 映射拒绝、截断、限流和空响应。
4. 用模拟模块或模拟 HTTP 增加离线测试，不调用真实服务。
5. 最后用单张已授权图片和独立输出目录进行 Slurm 小批验证。

异常分类约定：

- `connection / transient_api`：可重试的连接或临时服务错误。
- `truncated / json / fields / scoring / tags`：响应不符合输出契约，可尝试重新生成。
- `refusal / image / request`：样本级终止失败，不在续跑中反复请求。
- `Fatal`：配置、账号、依赖或服务协议错误，应停止整个运行并排查。
## 11. 常用命令与参数

### 11.1 默认一键进化

```bash
bash scripts/run.sh --mode evolve --images images --out evolve_01 \
  --sample-size 2 --max-rounds 3 --few-shot 3 \
  --workers 4 --max-requests 96 --production-max-requests 10000 \
  --allow-api
```

`evolve` 至少需要两个完整小批，因此 `sample_size=2` 时至少需要 4 张图片。

### 11.2 分步运行

```bash
# 抽样并生成 V7 Prompt 包
bash scripts/run.sh --mode seed --images images --out seed_01 \
  --sample-size 12 --few-shot 3 --max-requests 300 --allow-api

# 使用冻结包生产
bash scripts/run.sh --mode produce --images images --out full_01 \
  --prompt-bundle output/seed_01/prompt_bundle.json \
  --max-requests 10000 --allow-api
```

### 11.3 继承历史经验

```bash
bash scripts/run.sh --mode evolve --images images --out evolve_02 \
  --lessons output/evolve_01/production/lessons.json --allow-api
```

历史经验是已知错误类别的累计计数。判断一轮真实改进时，应查看该轮 `events.jsonl` 和 `summary.json`，不要把累计计数当作单轮失败率。

### 11.4 通用覆盖参数

- `--images DIR`：覆盖默认输入目录。
- `--out NAME`：指定 `output/` 下运行目录。
- `--workers N`、`--max-retries N`、`--max-tokens N`：覆盖并发和生成限制。
- `--model NAME`、`--judge-model NAME`：分别覆盖标注和质检模型。
- `--config configs/another.json`：使用另一份位于 `configs/` 的设置文件。
- `--dry-run`：只打印将运行的命令，不提交作业，也不发送图片。

### 11.5 离线结构校验与 HTML 审阅

```bash
bash scripts/run.sh --mode validate --out output/full_01
bash scripts/run.sh --mode viewer --out output/full_01
```

每次正常完成标注会同时生成 `viewer.html`。也可以对已有输出重新生成 HTML：

```bash
bash scripts/run.sh --mode viewer --out output/evolve_01/production
```

HTML 页面按样本和阶段展示原图、原文与译文、摘要二分类、1–5 分重要度、红线标签、额外信息，以及对应标注/质检模型和完整 Prompt。页面是单个 HTML 文件，不依赖网络或前端库。

图片仍保留在原目录。查看 HTML 时需要保持运行目录与图片根目录的相对位置；如果移动了图片，用以下方式指定新根目录：

```bash
bash scripts/run.sh --mode viewer --images "$PWD/images" \
  --out output/full_01
```

`validate` 不需要 API，只检查已发布四份 JSONL 的结构、评分、唯一性和引用，不重新进行模型语义判断。

## 12. 输出目录详解

普通 `seed` 或 `produce`：

```text
output/RUN_NAME/
├── metadata.jsonl
├── macro_blocks.jsonl
├── propositions.jsonl
├── additional_info.jsonl
├── manifest.json             # 输入根目录、控制摘要、相对路径样本列表
├── run_context.json          # 本次实际 Prompt、模型与阶段映射
├── viewer.html               # 可直接打开的标注审阅页
├── viewer_manifest.json      # HTML 样本数和缺失图片提示
├── summary.json              # 各阶段接受/失败/阻塞数量
├── events.jsonl              # 尝试、覆盖失败、终止和阻塞事件
├── failures.jsonl            # 最终失败/阻塞的子集
├── macro_diagnostics.jsonl   # 0600，粗块返工前后和复检证据
├── checkpoints/              # 每样本每阶段的恢复数据
├── lessons.json              # 已知错误类别累计计数
└── prompt_bundle.json        # seed 成功时生成，V7
```

`evolve` 另外包含：

```text
output/RUN_NAME/
├── evolution.json             # 轮次、通过率、请求数、停止原因、冻结摘要
├── prompt_bundle.json         # 最终实际冻结的 V7 包
├── lessons.json               # 进化经验累计
├── round_01/                  # 每轮独立四阶段结果和检查点
├── round_02/
│   ├── input_prompt_bundle.json
│   ├── round.json
│   └── ...
└── production/                # 最终全量结果，结构同普通运行
```

`macro_diagnostics.jsonl` 中的模型理由不是事实或新指令，不进入四份评测数据、Few-shot 或自动经验。`checkpoints/` 也仅供恢复，不应作为下游训练数据。

退出码：

| 退出码 | 含义 |
| ---: | --- |
| `0` | 所有选中样本完成 |
| `2` | 有有效部分产物，但仍有样本失败或预算不足 |
| `1` | 配置/运行错误，或没有候选可以进入生产/冻结 |

## 13. 离线测试与验收

在项目根目录执行：

```bash
python -B -m py_compile huawei_annotator/*.py
python -B -m unittest discover -s tests -v
bash -n scripts/run.sh scripts/annotate.sbatch
bash scripts/run.sh --dry-run --mode evolve --images images --out check_only --allow-api
```

测试使用假模型和模拟 HTTP，不读取真实密钥、不访问真实 API、不提交 Slurm 作业。覆盖：

- 新评分字段、非法布尔值/分数和红线标签。
- JSON 重复键、ID 重复、父子引用和额外信息锚点。
- 原图发送范围、文件名隔离、API 错误和线程安全预算。
- 粗块证据门禁、关键文字重读、定向返工和覆盖复检。
- Prompt 候选验证、达标冻结、预算隔离和全量样本复用。
- `hm_aigc` 账号参数、模型代理、图片消息和缺失依赖错误。
- 递归图片目录、相对路径 `sample_id` 与防路径穿越。
- HTML 中的图片相对路径、标注、模型和 Prompt。
- 完成任务零请求续跑、部分失败恢复和整轮 evolve 恢复。

提交代码前至少应满足：测试全部通过、Shell 语法通过、`git diff --check` 无空白错误、暂存区不包含图片/密钥/产物、README 命令与实际 CLI 一致。

## 14. 常见问题排查

### `scheduler=slurm` 报找不到作业环境

确认从项目根目录运行 `scripts/run.sh`，并检查 `conda_sh`、`conda_env` 路径在计算节点可见。普通 Linux 没有 Slurm 时把 `scheduler` 改为 `direct`。

### `run directory exists` 或 `configuration changed`

同一目录已经存在，或者输入图片、Prompt、模型、量表等发生变化。不要覆盖或混用，换一个新的 `--out`。若只是中断恢复，保持原参数并使用相同命令。

### `hm_aigc` 配置或依赖错误

`sub_account_name` 为空时填写账号名；提示 `hmwrangler is not installed` 时把提供该模块的环境装入当前 Conda 环境，或配置 `PYTHONPATH`。`openai_compatible` 模式出现 `API credential is not configured` 时，检查 `api_key_env` 或私有密钥文件。不要把密钥写入配置、命令行、日志或 Git。

### `non-retryable API status`

通常是鉴权、模型名、endpoint、请求结构或服务权限问题。先在该服务文档下检查统一适配层，不要通过无限重试掩盖配置错误。

### `transient_api / connection`

属于临时服务或连接问题，管线会按 `max_retries` 退避重试。预算耗尽时保留检查点，可调整下一次进程预算并续跑。

### `scoring / tags / fields`

模型返回了不符合契约的评分或字段。检查 `configs/prompts.json` 的命题 Prompt、`configs/scoring.json` 和实际模型 JSON 能力。错误事件会进入 `events.jsonl` 和后续经验回流。

### `coverage / unsupported / macro_grounding`

语义门禁未通过。查看 `events.jsonl` 定位阶段，再看 `macro_diagnostics.jsonl` 的引文和前后差异。不要直接把诊断中的模型理由加入永久 Prompt。

### 有 JSONL，但样本没有额外信息

`additional_info` 允许空数组。没有该行不代表流程失败；应结合 `summary.json` 和各样本事件判断。

### 本地没有 `output/` 或日志

运行目录由程序在 Slurm 作业中创建。若仅执行过 `--dry-run`，不会发送图片或产生标注产物。日志默认在 `logs/`，用 `squeue --me` 获取任务状态。

## 15. 安全、维护与版本迁移

### 15.1 提交前检查

```bash
git status --short
git diff --check
git diff --stat
```

`.gitignore` 必须继续排除 `images/`、`pilot_inputs/`、`.secrets/`、`output/`、`outputs/`、`logs/` 和 `.tools/`。不要绕过忽略规则强制添加数据或凭据。

### 15.2 V6 → V7

V7 将旧 `Core/Detail` 标签替换为 `summary_required` 与 `interp_score`，并把全部 Prompt、量表和 API 参数外置，增加检查点续跑。旧 V1–V6 Prompt 包和旧输出不能直接作为新生产输入；应使用当前代码重新 `seed` 或 `evolve`。历史 `outputs/` 仅用于对照，不会被自动删除。

### 15.3 推荐维护方式

- 标注规则变化：修改 `configs/`，重新做一个小批候选验证，再冻结新运行。
- API 服务变化：只改 `api_client.py` 和 `settings.json`，补模拟平台响应测试。
- 图片目录调整：保留原图不动；修改 `--images` 后使用新输出目录，`sample_id` 会保留相对路径。
- Schema 变化：同步修改 `schema.py`、Prompt、测试、README，并提升 Prompt 包版本。
- 断点格式变化：提升 `RUN_VERSION`，禁止跨格式恢复。
- 正式结果发布：保留冻结包、manifest、summary 和代码 commit，确保能够追溯实际生产配置。
