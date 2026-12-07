# 标注使用手册

本文给出从零开始的完整操作流程。推荐先小批试标注，人工检查通过后再全量生产。


## 当前交互入口

执行 `bash start.sh` 后，先回答是否从已有检查点导出展示报告。

- 选择 n，进入标注向导，确认图片、输出、迭代和 HTML 生成。
- 选择 y，进入展示向导，选择已有 `round_01`、其他轮次或 `production` 目录，导出阶段完整条目。
- 接着询问“是否收集已有阶段产物到 submission 提交包？”，选择 y 进入提交包收集；两项都选 n 才进入标注向导。

交互向导不再询问 API 调用次数上限，始终不限制。命令行模式仍可使用 `--max-requests` 与 `--production-max-requests` 按需设置上限，配置中的 `max_requests` 和 `production_max_requests` 可写 `null` 或 `0`。轮数、通过率和样本数量按各自参数执行。

展示向导可选择 TXT 后缀，默认放到所选图片根目录。例如 `image/261202/checkpoint_preview.txt`。将完整文本复制到本机 VS Code，保存为 `261202/checkpoint_preview.html`，与 `ar_demo_package` 等文件夹同级。报告内含标注文字，通过相对路径加载本机原图。

三阶段筛选要求元数据、粗块、原子命题都已通过，额外信息已有结果时同时展示。选择要求四阶段完整后，额外信息也需通过，允许合格的额外信息结果为空数组。定时更新间隔填 0 为单次，填 15 为每 15 秒更新；Ctrl+C 停止当前导出工具。

导出功能可以在其他终端的标注任务运行时使用。它读取检查点及清单，核对指纹，写入单独的报告文件。

## 从旧运行粗块继续到原子命题

遇到 `input images, prompt/schema version or semantic configuration changed` 时，不要删除旧运行。旧检查点仍有价值。

最简单的方式是保留旧运行，启动新运行：

```bash
bash start.sh
```

进入普通标注，在输出目录询问时选择一个新目录，例如 `evolve_02`。回答“是否复用另一个旧运行中已通过的元数据和粗块，从原子命题继续？”时输入 `y`，然后指定旧目录，例如：

```text
output/261202_0/evolve_01/round_01
```

程序只继承每张图片均处于 `accepted` 状态的元数据和粗块。新目录会核对当前图片状态，并重新建立阶段上下文。元数据和粗块不再调用华为 API，原子命题及后续阶段使用当前 Prompt 和量表运行。

旧目录保持原样。若想直接得到一套完整全量产物，可以在“是否执行循环迭代”处选择 `n`，不使用旧 Prompt 包，并启用上游复用。流程会先在当前样本上生成小批试标及 Prompt 包，再使用该包处理全部图片。新粗块无法继承的图片仍会由当前流程处理。

如果旧目录中的粗块检查点不满足当前 Schema，或者不是 `accepted` 状态，该图片不会继承，程序会从头处理。复用上游是显式恢复已通过的数据；生成结果本身的质量仍需检查点展示和原图复核。

## submission 提交包

`collect_submission.py` 把已有各阶段产物复制到与 `output` 并列的 `submission/` 文件夹，同时生成展示页面和说明文件。交互入口的第二问即指向该功能，也可以直接进入。

```bash
python collect_submission.py
python collect_submission.py --run output/evolve_01/production
python collect_submission.py --require-additional
bash start.sh --interactive --action submission
```

- 来源目录：使用配置的本次运行目录，存在 `production/` 时优先；不需要选择，程序会打印实际来源。命令行可用 `--run` 指定。
- 目标目录：项目根目录下的 `submission/`，重复运行会覆盖同名文件。
- 内容：四个阶段 JSONL、`manifest.json`、`summary.json`、`checkpoint_preview.html`、`readme.md`。
- 展示页面内嵌阶段产物文本，图片按相对路径加载（形如 `../image/<数据集>/<文件>`），不内嵌图片；移动页面时需保持相对位置。
- 缺少 `manifest.json` 或前三个阶段 JSONL 时报错退出，不生成半成品；缺少的可选文件会写进 `readme.md` 的“缺失文件”。
- `submission/` 属于生成物，已在 `.gitignore` 中忽略。

## 来源规则升级后的运行

粗块 `src` 只保存原图真实文字，视觉描述放入中文 `ps`。纯视觉粗块的 `src/tgt` 为空。

原子命题的非空 `src` 必须摘录当前粗块或相关粗块原文，保留原语种、字词和标点。跨块摘录以换行分开，并包含当前主块的原文。程序会对这些来源约束执行校验，失败后按 source 错误返工。

视觉命题使用空 `src`，`tgt` 为中文视觉事实，并由当前主块 `ps` 提供依据。报告中显示“视觉事实”。视觉事实与文字命题都继续使用独立的重要度和红线标签。

元数据阶段新增整图 `summary`：标注模型直接对整张图片生成一段中文摘要，2 到 5 句，不换行、不加前后缀。程序校验其为非空单段文字且不以“摘要”之类标签开头。

摘要另由独立质检阶段 `summary_review` 复核，使用 `judge_model` 并带原图，只审查摘要是否编造了原图无法支持的额外信息。质检会要求 `quote` 逐字来自摘要；有问题时带反馈重新生成元数据并再次质检，轮数与 `max_retries` 一致，用尽仍有问题则该样本元数据阶段失败。措辞、句数、标点和完整度不在质检范围内。

粗块与原子命题的译文新增保真门禁：`tgt` 只能包含译文本身，不得添加“对应的译文是：”“译文：”“翻译：”等引导语或解释；`src` 末尾没有句末标点时，`tgt` 末尾也不得添加句号、感叹号、问号或分号。违反时按 `translation_extra` 或 `translation_punctuation` 返工，独立质检也会把这两类问题作为 error 或 `translation` 问题退回。纯视觉命题（`src` 为空）不受标点门禁约束。

原子命题不再输出摘要必保二分类 `summary_required`，评分量表只保留 1–5 重要度和红线标签。

本次 Prompt 版本升级为 4，量表版本升级为 2，冻结包版本升级为 10。升级后以新运行目录重新试标，生成新 Prompt 包。旧结果仍可以导出展示，旧包需要重新生成。实际原图转写的正确性通过视觉质检核验。

## 服务器已有 Python 环境

直接使用服务器现有 Python，版本要求 3.10 或以上。项目业务代码使用 Python 标准库，华为接口通过内部 SDK 提供。PyTorch 可以导入说明当前环境具备 PyTorch，华为 SDK 还需在同一个解释器中可导入。

```bash
python --version
bash start.sh --check-env
```

环境检查会显示实际解释器、版本和环境目录，并导入 `hmwrangler_init`、`hmwrangler`，检查 `hm_aigc.aigc_managed` 是否可调用。该检查不调用模型。实际账号权限与服务连通性由正式请求验证。

确认环境后，直接编辑 `configs/settings.json` 并执行 `bash start.sh`。如有多个 Python，可显式指定。

```bash
PYTHON_BIN=/实际环境/bin/python bash start.sh
```

`conda: not found` 表示当前终端找不到 Conda 命令。部署使用现有 Python 即可。旧版使用了额外配置文件的用户，可将需要的设置合并到 `configs/settings.json`，默认入口统一读取这个文件。

## 交互向导使用步骤

首次部署按以下命令准备，直接编辑 `configs/settings.json` 中的运行参数和华为子账号。

```bash
git clone https://github.com/hitmhj/huawei_261128.git
cd huawei_261128
mkdir -p image/my_dataset
vi configs/settings.json
bash start.sh
```

将数据集整个目录放到 `image/` 下，例如 `image/my_dataset/英语/截图/01.png`。图片可以有任意层级。想只运行某个数据集时，把 `pipeline.image_dir` 设置为 `image/my_dataset`，或在交互中选择 n 后输入该路径。默认扫描 `image/` 下所有数据集。`sample_id` 相对于你确认的图片根目录生成。

运行前配置以下字段。

| 字段 | 含义及默认值 |
| --- | --- |
| `api.sub_account_name` | 目标机器的真实华为子账号，必填 |
| `api.model` / `judge_model` | 默认 `gpt-6.1-sol`，须由目标服务授权 |
| `api.model_agent` | 默认 `yibu` |
| `pipeline.image_dir` | 默认 `image`，建议指定本批数据集目录 |
| `pipeline.run_name` | 输出子目录名，默认 `evolve_01` |
| `pipeline.workers` | 并发图片数，默认 4 |
| `pipeline.max_retries` | 单项最大重试次数，默认 2 |
| `pipeline.sample_size` | 每批试标数，默认 2 |
| `pipeline.max_rounds` | 循环最多轮数，默认 3，至少 2 |
| `pipeline.min_pass_rate` | 候选晋级通过率，默认 1.0 |
| `pipeline.max_requests` | 试标/迭代调用上限，默认 null；null 或 0 表示不限制。交互向导忽略该键，始终不限制 |
| `pipeline.production_max_requests` | 全量调用上限，默认 null；null 或 0 表示不限制。交互向导忽略该键，始终不限制 |
| `pipeline.resume` | 是否允许恢复检查点，默认 true |

先检查 Python 环境。

```bash
python3 --version
python -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

启动时脚本检查 Python 版本，向导检查配置、账号是否填写，并实际导入 SDK 和检查 aigc_managed 接口。实际账号有效性、模型权限、网络和真实图片兼容性需要目标服务的首次调用验证。

典型交互如下，路径随部署位置变化。

```text
图片目录是 /home/user/huawei_261128/image/my_dataset，确认吗？ [Y/n] y
递归发现 120 张支持格式的图片。
输出目录是 /home/user/huawei_261128/output/batch_01，确认吗？ [Y/n] y
是否执行循环迭代，达标后自动全量生产？ [Y/n] y
并发线程数 [4]：
每项最大重试次数 [2]：
每批试标图片数 [2]：
每阶段最多保留的示例数 [3]：
最多迭代轮数 [3]：
整图通过率阈值（0 到 1，1 表示全部通过） [1.0]：0.95
试标/迭代 API 调用次数上限（0 表示不限制） [0]：
全量生产 API 调用次数上限（0 表示不限制） [0]：
是否生成 HTML 可视化报告？ [Y/n] y
确认使用华为 API 发送图片及文本并开始运行？ [y/N] y
```

`y/yes/n/no` 大小写均可。路径确认输入 n 后可以重新填写，空格和中文路径可以直接输入。所有路径相对于项目根目录解析，也接受项目内绝对路径。退出使用 Ctrl+C。最终确认按回车会取消。

选择循环迭代时，第一批形成候选及 Few-shot，后续批次验证。`min_pass_rate=0.95` 表示验证批次中至少 95% 图片完成四阶段标注并通过门禁。每批 2 张时通过率只有 0、0.5、1，若要区分 95% 和 100%，请增大批次。该比例是自动门禁通过率，语义质检仍由模型判断。

不循环时会继续询问是否使用已有冻结 Prompt 包。选择 y 可指定包路径并直接全量生产。选择 n 会运行一次 `seed` 并冻结包，然后 `produce`。这一路径由你选择跳过多批候选验证，通过率阈值用于循环模式。试标阶段返回失败时不会继续启动全量。

```text
output/batch_01/
├── evolution.json           # 循环模式的轮次、达标和停止原因
├── round_01/ ...            # 循环模式各批产物
├── seed/                   # 单次试标模式的试标产物及 Prompt 包
└── production/
    ├── metadata.jsonl
    ├── macro_blocks.jsonl
    ├── propositions.jsonl
    ├── additional_info.jsonl
    ├── checkpoints/
    ├── events.jsonl
    └── viewer.html
```

部分目录仅在对应模式下生成。HTML 选择适用于本次试标、各轮迭代和全量生产。选择 n 时保存 JSONL、日志、Prompt 包和检查点，跳过 HTML 生成。已有旧报告会保留，内容以其生成时的结果为准。全量中部分样本失败时，查看事件及 HTML，进程返回非零退出码。循环未达标时查看 `evolution.json`，全量目录可能尚未生成。

再次执行相同入口、确认相同目录和选项，会询问是否续跑。恢复前会核对配置和图片指纹，成功阶段可以跳过。选择 n 会退出，随后重新启动并指定新目录。修改标注语义相关配置后请使用新目录。更换运行模式也使用新目录。跨机器迁移旧输出可能因为图片文件属性变化而无法恢复，应在新机器新建运行。

调用预算支持 JSON 的 `null` 或 `0` 表示不限制，交互中输入 `0` 表示不限制。有限预算按每次进程计数，恢复运行会重新获得该次启动的预算。只调整预算时可使用相同输出目录续跑。迭代报告中的 `requests.evolution.limit` 和 `requests.production.limit` 为 null 时表示不限制，used 仍记录本次调用次数。`seed` 和 `produce` 使用各自上限。调用次数与图片数不同，同一张图片可能经历多个标注、质检及返工请求。一个输出目录只由一个进程使用。

旧版 `images/` 数据目录仍可通过配置和命令行使用。旧的带参数 Shell 命令仍走原始命令行入口。交互配置不会自动写回文件，长期使用的设置请写入 `configs/settings.json`。

| 遇到的情况 | 处理方式 |
| --- | --- |
| 子账号未填写 | 编辑实际使用的配置文件的 `api.sub_account_name` |
| SDK 模块缺失 | 激活公司提供的 Python 环境，或按内部说明设置 PYTHONPATH |
| 环境内解释器名称不同 | 使用 `PYTHON_BIN=/实际环境/bin/python bash start.sh` |
| 找不到图片 | 确认目录和支持的扩展名，符号链接会被跳过 |
| 循环图片不足 | 至少 4 张，每批试标数不超过总数的一半 |
| 输入与输出重叠 | 输入放 image 下，输出放 output 下 |
| 旧运行不相容 | 使用新的运行目录名 |
| Prompt 包不匹配 | 使用当前量表、分类体系和 Prompt 生成的新包 |
| API 报错 | 检查目标服务网络、子账号权限和模型授权 |

运行前直接在 `configs/settings.json` 中填写账号和参数。仓库发布版本中的账号留空。图片和运行产物按 `.gitignore` 处理。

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
which python
python --version
bash start.sh --check-env
```

确认华为模块可导入：

```bash
python -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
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
阶段 元数据 进度 1/12 | 状态=通过 | 样本=scene/menu_01.jpg | 耗时=6.18秒
阶段 元数据 进度 2/12 | 状态=失败 | 样本=document/report_02.png | 耗时=2.75秒 | 错误码=truncated
阶段 元数据 完成 | 耗时=21.44秒 | 通过=11 | 失败=1 | 上游阻塞=0 | 复用=0 | 断点恢复=0 | 终止跳过=0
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
4. 粗块与命题的译文是否只含译文本身，且标点与原文对应。
5. 元数据中的整图摘要是否为一段连续中文文字，且没有前后缀。
6. `interp_score` 是否符合 1–5 分量表。
7. 红线标签是否正确。
8. 模型和 Prompt 是否符合预期。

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
语言、目标语言、领域分类和整图中文摘要
```

### `macro_blocks.jsonl`

```text
按视觉功能分区的双语粗块
```

### `propositions.jsonl`

```text
原子命题、1–5 重要度和红线标签
```

### `additional_info.jsonl`

```text
图外补充信息
```

## 13. 重新生成 HTML

启动时会询问“是否生成 HTML 可视化报告？[Y/n]”。回车或 y 表示生成，n 表示跳过。命令行的试标、迭代及生产模式可以用 `--no-html` 跳过生成。已有结果也可单独生成报告。

```bash
bash start.sh --mode viewer --run demo_01/production
```

这条命令读取保存的标注和运行上下文来生成 HTML。HTML 选项可以在续跑时调整，检查点仍按标注配置和图片指纹校验。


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
python -c "import hmwrangler_init; from hmwrangler import hm_aigc; print('OK')"
```

### `sub_account_name must be configured`

填写 `configs/settings.json` 的 `sub_account_name`。

### `no supported images found recursively`

检查图片目录和扩展名。

### `run directory exists`

该 `--out` 已存在。续跑就使用相同参数；做新实验就换新的 `--out`。

### HTML 中图片缺失

保持输出目录和图片根目录的相对位置，或者用 `--images` 重新指定。
