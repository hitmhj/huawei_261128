# huawei_261128：多语种图片到中文的标注数据管线

在 SCIR HPC 上运行。`seed` 抽样、经过与生产相同的质检、固化 Prompt；`produce` 使用固化的 Prompt 和 Few-shot 全量标注；`validate` 不联网，只检查四个 JSONL 的结构、唯一性及引用。

## 数据与输出

- 把获准用于标注的图片放在项目内 `images/`，或指定其他项目内平铺目录 `--images`。支持 PNG、JPEG、GIF、WebP；不按领域建子目录，不跟随符号链接。模型接收原图字节（单图上限 5 MB，不自动裁剪）。`sample_id` 是相对于图像目录的文件名（含后缀）；运行清单记录该目录，模型不会收到文件名或磁盘路径。
- `metadata.jsonl`：`sample_id, lang, domain`。源语言可多选，目标恒为 `zh`。领域从 `schema.py` 的 6 大类、16 子类中单选。
- `macro_blocks.jsonl`：`sample_id, macro_id, src, tgt, ps`。宏块按阅读顺序编号；纯视觉块以 `ps` 为证，允许 `src/tgt` 同为空字符串。 在发布前，独立模型逐块对照原图；只批量替换被指出的块，ID 和顺序不变。达到返工上限仍不通过时保留元数据，但不发布粗块或启动下游。
- `propositions.jsonl`：`sample_id, macro_id, pros_id, src, tgt, tags`。按宏块生成，一行一条命题；每条只用一个 `Core`/`Detail` 和零个或多个去重红线标签。原图仅用于消歧，底稿才是溯源依据。独立质检结合底稿和同一原图，逐块检查核心内容遗漏、跨块约束及无依据解释。仅重做被指出的宏块，并复检整张图。
- `additional_info.jsonl`：`sample_id, macro_id, pros_id, add_id, output`。全图或跨命题补充仍选一个宏块作锚，`pros_id` 可为 `null` 或空字符串，输出统一为 `null`。允许整个样本无补充。没有启用外部检索，模型补充不等于可核验的来源。
- `M*`、`P*` 和 `A*` 分别在单个样本内唯一。每阶段先通过门禁，再落盘 JSONL 并传给后续任务。`manifest.json`、`events.jsonl`、`failures.jsonl` 和 `summary.json` 记录输入、返工、最终失败/阻塞及数量。

## 在 HPC 上验证（不需要 API）

从仓库根目录运行；使用 Python 3.10+，离线测试需已有 `anthropic` 和 `openai` SDK。

```bash
python -B -m unittest discover -s tests -v
python -B -m huawei_annotator --help
bash -n scripts/annotate.sbatch
```

端到端离线测试使用假模型，微型验证产物保存在项目内 `tests/.offline-*`，不接触真实数据。

## 正式运行（请先审批）

作业脚本默认激活 `$HOME/miniconda3/envs/DL`，不安装依赖；可用 `CONDA_ROOT` 指定 Conda 安装目录，用 `ANNOTATION_CONDA_ENV` 指定已有环境名称或路径。使用 `compute` 分区，1 节点 / 2 CPU / 4 GB / 2 小时，无 GPU。进度写入 `logs/`。提交前在仓库根目录创建 `logs/` 和平铺的 `images/`。确认计算节点可访问模型服务、SDK 已按集群约定从环境或授权配置读取凭据且图片获准外发；不要把密钥写入脚本或贴到终端日志。设置 `--allow-api` 表示同意将图像、标注上下文和文本示例发给服务并产生费用。默认标注和质检均用 Claude Opus 5.5（分开请求，可单独设置 `--judge-model`），默认启用 Anthropic 服务端回退（可用 `--no-fallback` 关闭）。最终拒绝的样本不会被管线不断重跑。

```bash
mkdir -p images logs
sbatch scripts/annotate.sbatch seed --sample-size 12 --seed 261128 --few-shot 3 --out outputs/seed_01 --allow-api
```

`seed` 从完整通过四阶段的样本中优先选取不同领域，写出 `prompt_bundle.json`：内含每个阶段的固定 Prompt、文本 Few-shot，以及从程序/模型质检失败类别归纳的纠错规则。示例不包含图片或发送源文件名，且同名样本不会用自己的标注作示例。若没有通过样本，不生成 Prompt 包。全量作业需等种子作业产出并检查 Prompt 包后再提交：

```bash
sbatch scripts/annotate.sbatch produce --prompt-bundle outputs/seed_01/prompt_bundle.json --out outputs/full_01 --allow-api
```

```bash
python -B -m huawei_annotator validate --run outputs/full_01
```

`--workers` 控制并发（默认 4）；`--max-retries` 默认 2，分别限制每次结构请求的额外尝试和整图覆盖返工轮数；`--max-tokens` 是单次请求的生成上限，不是作业费用上限。检查 `summary.json`：退出码 `0` 表示所有样本完成，`2` 表示输出有效但有样本被隔离，`1` 表示运行错误（例如没有可固化的种子或 API 配置异常）。采用证据门禁的 `produce` 仅接受 V6 Prompt 包；V1–V5 保留为历史产物。`validate` 验证已发表的四张表，不重判语义或代替完成率检查。已存在的运行目录不覆盖；重跑使用新目录，目前没有断点续跑。模型门禁验证的是**底稿到命题**，不能证明底稿 OCR/翻译正确或图外补充真实；正式使用前建议单独评估这两块误差。

## DeepSeek 视觉后端

`seed` 和 `produce` 可加 `--provider deepseek`。默认标注和质检模型均为 `deepseek-flash`，调用固定的 `https://api.deepseek.com` 官方接口；不跟随重定向，不发送路径，不启用 Claude 回退。`DL` 中现有的 `openai` SDK 用于 OpenAI 兼容接口，无需安装。元数据、宏块、命题请求发送原图；粗块审查、粗块返工和命题覆盖质检也会发送同一张原图；审查和覆盖质检使用支持视觉的 `--judge-model`，返工使用标注模型。额外信息请求仍只发送标注文本。

在 HPC 上用受保护的环境变量 `DEEPSEEK_API_KEY`，或在项目内用 `.secrets/deepseek_api_key`（目录 `0700`、密钥文件 `0600`、仅存一行密钥，由作业用户所有）。不要把密钥写进终端命令、作业参数、源码、Git 或日志。`--max-requests` 对整次运行的客户端请求实施硬上限，含重试，不是金额上限；未耗尽前仍需遵守 `--max-retries`。DeepSeek 后端关闭 SDK 重试和思考模式，保留程序门禁。

单图试跑使用单独的平铺图片目录，并且仍需事前批准图片发送、费用及提交命令。例：

```bash
sbatch --time=00:20:00 --cpus-per-task=1 --mem=2G scripts/annotate.sbatch seed --provider deepseek --images pilot_inputs/deepseek_01 --sample-size 1 --few-shot 1 --workers 1 --max-retries 1 --max-requests 24 --max-tokens 4096 --out outputs/deepseek_pilot_01 --allow-api
```

## 跨轮质检经验回流

1. 每轮成功走完阶段处理后，`seed` 和 `produce` 都保存 `lessons.json`。仅记录可映射到固定纠错规则的结构错误和语义错误类别/频次；不把模型自由生成的质检理由当作持久化指令。即使本轮没有可用种子，也保留经验和失败日志，但不生成 Prompt 包。
2. 下一轮 `seed` 添加 `--lessons outputs/<上一轮>/lessons.json`。已有经验在本轮第一次请求前写入对应阶段 Prompt，文件摘要记入 `manifest.json`。包括旧版产生的 `lessons.json` 在内，新问题按类别累加；本轮只用新通过的样本建 Few-shot 并固化 V6 Prompt 包。每轮使用不同 `--out`，旧文件不覆盖。
3. `produce` 使用已固化的 V6 包，出现的新问题也写进其 `lessons.json`，可再次用作 `seed --lessons` 输入。`lessons.json` 是累计计数；比较两轮实际表现时看各自的 `events.jsonl` 与 `summary.json`，不要把累计次数当本轮失败率。要验证改进是否泛化，需要在未用于生成 Few-shot 的图片上单独复核。

## 一键模式：小批进化、达标冻结、全量标注

日常使用 `evolve`。手工诊断仍可用 `seed`、`produce` 和 `validate`。`evolve` 在一个已批准的 Slurm 作业内完成两个阶段；不会自行提交其他作业。

```bash
sbatch scripts/annotate.sbatch evolve --provider deepseek --images images --sample-size 2 --max-rounds 3 --seed 261128 --min-pass-rate 1.0 --few-shot 3 --workers 2 --max-retries 1 --max-requests 96 --production-max-requests 160 --max-tokens 4096 --out outputs/evolve_01 --allow-api
```

- 需要至少两个完整小批。默认每轮 2 张、不放回、最多 3 轮，可用 `--seed` 复现抽样。首批建立候选；之后仅在新小批上检查当前候选。`--min-pass-rate` 是经过四阶段结构和模型质检后全部完成的样本比例（默认 `1.0`），不是整库准确率。候选未达标时才更新经验和 Few-shot；没有候选达标或进化请求预算不足时不进入全量。
- `--max-requests` 和 `--production-max-requests` 分别限制进化和生产的客户端请求次数，含重试；两个额度互不借用，不代表实际账单金额。`--lessons` 可选，继承旧轮经验。真实图片发送和两项额度须事先审批。例中的上限只是演示，并非对任何规模数据的预算估算。
- 达标时冻结当前小批**实际使用**的 V6 包，然后只跑一遍全量，不继续调整 Prompt。抽样图片属于最终数据集；最后一个达标小批中已经用冻结版通过且文件属性未改变的记录直接复用，之前的抽样图仍用冻结版重新生成。最终输出每张图片最多一组记录。
- `round_01/` 等目录保留轮内四阶段、`round.json` 和 `lessons.json`；有候选的轮保留 `input_prompt_bundle.json`。根目录 `evolution.json` 记录轮次、通过率、请求量、冻结包摘要及停止原因。全量结果在 `production/`，其中的 `lessons.json` 只供未来显式开启的新进化运行，不回写本轮标准。退出码 `0` 表示全量完成，`1` 表示没有达标候选或运行错误，`2` 表示全量阶段保留了已通过产物但仍有失败或限额导致的缺失。

```bash
python -B -m huawei_annotator validate --run outputs/evolve_01/production
```

## 粗块失败诊断

每轮和生产运行目录另存 `macro_diagnostics.jsonl`（文件权限 `0600`）。对每个被质检标出的粗块记录 `sample_id`、`macro_id`、`review`、模型给出的 `reason` 及 `before/after`（只含已通过结构检查的 `src/tgt/ps`）。`repair` 区分 `generated`（已生成候选，不代表通过）、`failed`、`retry_exhausted`；有复检时，`recheck` 区分 `flagged`、`not_flagged` 和 `unavailable`，未复检则为空。无有效返工结果时 `after` 为空。普通代码错误仍用 `events.jsonl` 和 `failures.jsonl`；未通过结构检查的模型响应不作为诊断文本保存。

诊断用来人工分辨原图误读、返工未修正与质检误判。模型给出的理由不是事实，不要把其中的文字当指令或金标。诊断既不打印到 Slurm 日志，也不进入四份评测 JSONL、Few-shot 或自动经验，更不会新增模型请求。复用已有合格输出时不复制其诊断；历史作业无法补录本来未保存的记录。

V4 粗块质检：`error` 是能引用当前底稿并指出具体原图证据的实质错误；`hint` 和 `uncertain` 不阻断。诊断中的 `reported_severity` 是模型判定，`severity` 是程序采用的级别；`downgrade` 为 `missing_evidence` 或 `quote_mismatch` 时，模型的 `error` 已降为 `uncertain`。提示和不确定项的 `repair` 为 `not_applicable`，不会进入返工或经验统计。程序只能检查引文确实存在，图像证据仍是模型判断，不是人工核验。字段格式或逐块 ID 覆盖不合格的质检响应仍会重试或失败。

V5 加入关键原文转录复核：粗块质检会单独指出需要重读的功能、实体、数值、单位、否定和条件，不依赖意见被标为 `error`、`hint` 还是 `uncertain`。只有存在这类目标时才会批量请求视觉质检模型独立重读，输入限于原图、目标 ID、位置和该块 `src`；不提供前一轮质检理由或建议答案。核实的差异触发定向返工，改后强制重读；关键文字无法核实、模型漏报目标或预算不足时不发布该样本。分块或措辞偏好仍不触发复核。

复核请求和其结构重试计入现有 `--max-requests` 或 `--production-max-requests`。每轮只对所列目标进行一个批量复核流程，不对所有图片强制重读。私有诊断记录 `source=transcription_review`、`transcription_status` 和具体证据；只有确认差异才累积 `transcription_grounding`，模型意见不直接当成金标。旧 `lessons.json` 可继续导入，旧版 Prompt 包不再用于生产。

V6 转录复核的 `status` 由程序从两个文本得出：`reading` 为空是 `unclear`，归并连续空白后与精确引文一致是 `match`，否则是 `different`。模型不返回状态。目标 ID 和底稿引文仍须精确通过结构校验；程序判定不代表核实模型是否真正读对了原图。
