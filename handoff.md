# PuYu Windows 训练交接

更新日期：2026-11-26。交给 Windows 电脑上的新对话使用。

> 本文位于项目根目录。当前入口与限制见 [模型说明](docs/model-migration.md)，不含作文的最新结果见 [评测摘要](docs/member5/evaluation-status.md)。请先读本文，再检查 Windows 上实际收到的文件和运行环境。用户是项目 **5 号**，目前在验收交付并整理 A/B/C 评测。本文记录已知事实和未确认事项；没有附带模型权重，也不表示代码、数据已自动同步到 Windows。

## 1. 项目要解决什么

项目：璞玉计划 / PuYu，英语作文智能批改。研究教师模型生成的反馈能否帮助小模型。本轮取消 D，筛选效果留待后续研究。

一个学生模型分别处理三个任务，不要求一次生成整份批改报告：

| 任务 | 标准输出 | 数据来源 |
|---|---|---|
| 作文评分 `essay_scoring` | `{"scores":{"cohesion":3.5,"syntax":3.0,"vocabulary":3.0,"phraseology":3.0,"grammar":3.0,"conventions":3.0}}` | ELLIPSE |
| 作文反馈 `essay_feedback` | `{"feedback":"一段针对原文的英文反馈"}` | LEAF，及教师生成数据 |
| 语法纠错 `grammar_correction` | `{"corrected_text":"完整纠正后的英文原文"}` | WI_LOCNESS |

评分六维保留小数，合法范围1～5；不要取整、吸附半分档、截分或另外计算作文总分。反馈模仿 LEAF，不强制拆成总体评价、问题片段、修改建议、解释等字段。

### 当前基础模型：用户已明确决定为 Qwen3-1.7B

使用官方 `Qwen/Qwen3-1.7B`。此前用过的 Qwen2.5-0.5B 已成为历史版本。

这里“原始模型”指未经**本项目**微调的官方 Qwen3-1.7B，不表示该官方模型只经过预训练；不要擅自换成其他 Base/Instruct/参数规模的变体。

| 组别 | 定义 |
|---|---|
| A | 官方 Qwen3-1.7B，不做本项目训练 |
| B | 同一官方基础模型，用原始人工标注三任务数据进行 SFT/QLoRA |
| C | 同一官方基础模型，用原始数据＋基本格式合格的教师反馈训练 |

C 已从官方基础模型重新初始化 LoRA 完成训练。旧 Qwen2.5 结果仅供历史参考。

## 2. 用户负责什么，其他人负责什么

| 成员 | 当前分工 |
|---|---|
| 1号 | 项目统筹、接口、代码与网页集成、协调交付 |
| 2号 | 原始数据处理；负责 C 数据混合程序、批量推理程序、评测表格和图表整理 |
| 3号 | 教师 API、Prompt、生成新反馈、内容筛选与数据质量记录 |
| 4号 | 共用训练框架、B 模型训练、GPU 环境和生成异常排查 |
| **5号（用户）** | 实验设计、数据量/采样/训练预算确认、C 训练验收、统一自动评测、验收和结果分析 |
| 6号 | 网页接入、匿名 AI 裁判评反馈、系统演示；已协助完成 C 训练和第一轮抽样自动评测 |

用户已把“混合程序、批量推理程序、图表制作”交给2号，不要不加检查就替他重写。分派不代表2号已完成交付。

## 3. 用户此前做了什么

1. 确定三组实验方案、三任务接口、LEAF 整段反馈格式、评分保留小数及失败留存方式。
2. 本地补齐三任务评测程序与说明，包括评分、反馈参考相似度、人工评价材料/汇总、ERRANT纠错评测。
3. 多次接收4号的小批量模型预测，核对 ID/划分/参考并运行评测。早期出现尾部字符、固定分数、反馈重复及JSON不完整。
4. 只读检查4号训练/推理附件，并用官方分词器和公开算法做了 CPU 级复现。没有在本对话中进行 GPU 训练。
5. 核对了 6 号交付的 C 模型与 A/B/C 抽样评测。Windows 训练环境尚未验证。

曾准备一个单独 A 模型试跑入口，但用户明确暂缓，未执行。它仍指向旧 Qwen2.5，不可直接当成新的 Qwen3 A 对照脚本。

用户另称自己直接使用原始 Qwen3-1.7B 能正常输出评分。11 月 26 日的核对包中已取得同条件的 A/B/C 预测。

## 4. 历史联调：2026-11-20 的 val_tuned 结果

当前应先看 [11 月 26 日交付摘要](docs/member5/evaluation-status.md)。以下保留 B 早期调试记录。

当时的附件：`pred_B_qwen3_val_tuned.jsonl`，共20条：10条评分、10条反馈。全部对应本地 validation，题目与内嵌参考答案一致。

| 项目 | 当时实测 |
|---|---|
| 评分完整合法 | **10/10，60/60维度有效** |
| 评分宏平均 MAE / RMSE / QWK | **0.450000 / 0.604986 / 0.083968**，六维均有定义 |
| 分数是否仍全相同 | 否，共8种完整六维组合 |
| 反馈完整合法 | **9/10**，1条结尾 `")`，JSON未正常闭合 |
| 反馈参考相似度 | 仅9条有效反馈：ROUGE-L F1=0.123668，SacreBLEU=0.898389（0～100） |
| 语法纠错 | 未提供预测，尚未完成实际模型联调 |

反馈失败ID：`leaf:47131606bc92f306cea079ff`。没有修补后算分。

**解释：格式基本接通，不能说评分效果已经好。**同一批10篇上，不看作文、每维一律给3分的简单基线：MAE=0.483333，RMSE=0.598776，QWK约0。当前B的MAE仅略好、RMSE略差，QWK较低；样本很小，尚无原始A同条件结果，不可当作最终效果结论。

最新预测未附其实际 checkpoint、训练命令或环境版本。11月20日已同步main的Qwen3训练/推理脚本，但仍不能确认它们就是这份预测的实际运行版本。因此不能确定4号到底改了哪些设置，也不能认定下面每个旧风险仍发生在最新B上。

## 5. 已检查过的4号附件：问题和证据

### 5.1 已复现：推理的硬性禁重复可能破坏 JSON

已收到的 `inference.py` 中有：

```python
no_repeat_ngram_size=4
repetition_penalty=1.1
```

使用官方 Qwen3 分词器和 Transformers v4.57.6 的禁重复算法做了复现，没有下载模型权重：

- 六维全3.0的合法评分JSON，有18个目标token位置会被该4-token禁重复规则禁止。
- 当时5篇评分验证作文的正确参考答案，都与该规则冲突。

这证明存在推理约束冲突，不证明它解释全部异常。建议先只禁用该限制（设0），固定模型/输入/其他参数做对照；不能一边重训、一边换样本后归因。软惩罚1.1可作为后续单独检查项，不是已确认根因。

上述是**旧附件**的发现；11月20日同步的main根inference.py已注释该参数，不能继续声称当前仓库仍显式开启。val_tuned是否来自这套代码仍需运行记录确认。

### 5.2 条件性风险：预处理的 labels 不一定等于最终 batch

训练函数手工将用户输入的labels设为-100，并把PAD设为EOS，未指定自定义collator。

- 某些旧默认collator会从input_ids重建labels，使用户掩码失效；PAD=EOS时还可能屏蔽真实结束符。
- 已对旧官方collator非MLM分支做列表张量替身回放，复现该行为；检查的新版本有保留传入labels的路径。
- **不知道队友实际依赖版本，不能宣称她一定中招；也不能仅凭源文件写了-100就宣称正常。**

必须在实际 Trainer 创建后检查一个真实batch：用户输入不计loss，完整目标回答与真实结束符参与loss，只有padding被排除。保存版本和解码检查结果。

### 5.3 长度过滤是重要的数据决策

收到的 `train_qlora.py` 默认1024；后来的 `train_qlora(1).py` 默认512，两者都将超长样本**整条删除**，不是截断后继续训练。

使用附件原预处理函数、官方分词器及本地两个原始train文件演算：

| 任务 | 原始条数 | 长度1024保留 | 长度512保留 |
|---|---:|---:|---:|
| 评分 | 3520 | 3369 | 1328 |
| 人工反馈 | 4018 | 3929 | 387 |
| 纠错 | 1714 | 1675 | 1142 |
| 合计 | 9252 | 8973 | 2857 |

这些是默认参数下的本地演算，**不是实际B训练记录**。实际文件/参数/分词器不同，数字会变。

512下反馈大量被删，混合前原始∶教师=1∶1，也可能在过滤后失去该比例。必须按任务、来源统计进入训练的数据，而不是只统计2号导出的文件行数。不要为省显存直接截没目标答案。

### 5.4 试跑与正式训练不能混淆

两版默认 `max_steps=10`，恰好为10时只取前20条。不能据此称正式多任务B已完成。本地按文件名顺序读取，前20条全为评分，512过滤后仅7条；实际顺序、输入与启动参数待核实。

建议将独立debug开关与正式max_steps分开，试跑按任务抽样，正式配置显式保存。

修订版梯度累积16→8，而单卡microbatch仍1：单进程有效batch从16变8，预算改变；不能仅凭注释声称大幅降低单次显存峰值。训练长度、dtype和microbatch等应按实际硬件验证。

### 5.5 11月20日已同步的main补充

main新提交d71397f带入根inference.py、修订版Qwen3 train_qlora.py及balance_data.py。本次没有修改这些队友运行代码。

- 根inference.py已注释4-token禁重复，repetition_penalty=1.05；但硬编码test，limit默认-1时half=-1，每个分池都会漏最后一条，不能直接作为验证集/全量入口。非评分池还会混入纠错。
- balance_data.py重采样原始评分，不是教师混合；输出train_balanced.jsonl不匹配train-*.jsonl，需明确传路径且避免与原始文件重复混加。其显示的“原始总量”不含被删去记录，不作为输入统计依据。
- 验证集开发、样本过滤统计、真实batch labels以及恢复训练能力仍需验收，代码存在不等于已经通过Windows训练验证。

### 5.6 已排除或尚未证实的猜测

- 官方分词器中151645确实是 `<|im_end|>`，不是已确认写错EOS ID。
- 当前官方Qwen3模板下，训练与推理关闭thinking的前缀匹配，没有复现模板边界不一致。
- 本地9252条原始目标JSON均可解析，没有发现该原始包提供坏JSON标签。
- 新附件已按长度过滤，不可继续把“训练答案被直接截断”当作本版已确认原因。
- 过去反馈未闭合不等于已证明达到max_new_tokens；需要生成token数与实际停止原因。

## 6. C 的实际训练数据

6 号使用核对包内的 `C-data-audit/train_C_fixed.jsonl`。512 token 过滤后共 2,991 条（原始数据 2,857 条、教师反馈 134 条），教师占 4.48%，未为凑比例重采样。B 使用的文件及是否重采样待 4 号确认。

## 7. 评测程序与已确认规则

| 功能 | 入口 |
|---|---|
| 六维评分 | `python -m evaluation.scoring` |
| 反馈参考相似度 | `python -m evaluation.feedback` |
| 反馈人工评价材料/汇总 | `python -m evaluation.feedback_review` |
| 纠错ERRANT | `python -m evaluation.correction` |

- 评分MAE、RMSE、QWK先逐维计算，再对有定义维度做宏平均并报告数量。
- QWK使用实际数值距离的二次权重（`quadratic_actual_score_distance`），不取整，不把3.7等小数变成等距类别索引。
- 原始`raw_output`优先；不拿修复后的解析值掩盖坏回答。缺失、重复ID、格式错误和失败全部保留。
- 评分按维度判断：合法JSON缺一个维度，其余合法维度仍可算；整个JSON不可解析则六维失败。
- 常规指标仅对有效配对计算，另报覆盖率。评分失败额外4分误差惩罚为项目补充指标，不是预测值，也不用于反馈/GEC。
- 反馈ROUGE/BLEU/可选BERTScore只表示参考相似度，不表示内容正确率。本轮由 6 号组织 AI 裁判，沿用四维 1～5 量表 v0.2。现有程序可导入并汇总裁判评分。
- GEC已实现ERRANT全文参考及对齐M2入口，全文结果不冒充官方逐句成绩；当前包没有带答案的GEC test，不能拿train代替test。
- 小批次混合文件先按任务拆预测，再按交付ID抽取各自参考子集。不要拿整份验证集当这10条的应评范围，也不要把另一任务ID记成额外预测。
- 训练用train，开发用validation；旧test小批次被用于发现错误，不能再声称这些样本是从未接触的最终测试。后续冻结评价方案后执行正式测试。

Windows评测命令示例，路径均换成实际路径，输出目录必须不存在：

```powershell
python -m evaluation.scoring --gold <该批评分参考子集.jsonl> --predictions <评分预测.jsonl> --model B_Qwen3 --split validation --output-dir <新结果目录>
python -m evaluation.feedback --gold <该批反馈参考子集.jsonl> --predictions <反馈预测.jsonl> --model B_Qwen3 --split validation --output-dir <另一个新结果目录>
```

尖括号是说明性占位符，不能原样复制执行。预测至少有id、task、raw_output；错误保留status/error。只保存新生成部分，不把输入或参考答案当作模型输出。不要以“必须每条合法”为由事后剪裁修复。

## 8. 接手时先做什么

C 模型已训练并验证重载。复算上一轮结果需要核对包里的参考答案、原始预测和仓库评测程序。2 号已交付 A/B/C 的固定 160 题补测预测，5 号已完成三项自动评测。评分和反馈用测试集，纠错用验证集。反馈内容由 6 号组织匿名 AI 裁判评价。见 [11 月 30 日自动评测汇总](docs/member5/abc-followup-results-20261130.md)。网页暂定接入 C。见 [最终补测分工](docs/member5/experiment-plan.md#最终补测分工)。

## 9. 模型和 Windows 环境：迁移时容易弄错的地方

- 这份Markdown不含权重。Qwen3官方基础权重可在Windows下载或拷贝完整缓存；需要使用B时，还要4号实际B适配器/合并模型及对应配置。
- `save_pretrained()`保存的LoRA适配器不等于完整基础模型。仅有适配器无法替代基础权重；也不能认为它包含完整续训状态。
- 正式恢复中断训练还需optimizer/scheduler、trainer state、随机数等checkpoint状态及代码的恢复入口。附件没有显式resume参数，不默认已支持无缝续训。
- Mac的venv、/private/tmp和/Users路径不能直接搬到Windows。新建独立环境，路径通过参数配置，如`D:\PuYu`仅为示例。
- Qwen3官方提示transformers低于4.51.0无法识别qwen3。不能把旧环境最低4.38的可选BERTScore要求当成训练要求；也不直接盲装全部最新包，需验证TRL API与collator行为并固定版本。
- bitsandbytes/QLoRA是否适用于实际Windows、CUDA和GPU组合，先按官方兼容矩阵验证；不能断言只能WSL2，也不能假定任意Windows机器都可直接照跑。
- `bf16=True`须核对硬件支持，切换fp16时也要同步量化计算dtype等并验证；不要同时开启bf16/fp16。
- 旧inference.py强制离线模式；若Windows没缓存模型，会加载失败。先确认联网下载或正确本地路径，再决定是否开启离线。
- 训练、Web和可选BERTScore建议隔离环境；此前验证的Gradio与Transformers存在huggingface-hub版本冲突，不为评测去破坏网页环境。

官方核对入口：[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)、[bitsandbytes安装与兼容](https://huggingface.co/docs/bitsandbytes/main/en/installation)、[TRL SFT](https://huggingface.co/docs/trl/sft_trainer)。实际运行API以锁定版本为准。

## 10. 文件在哪里、Windows 必须带哪些材料

Git远程：`https://github.com/LilJM258/PuYu.git`。

Mac 实际 Git 仓库为 `/Users/liljm/Desktop/璞玉计划/PuYu`。以仓库根目录的本文件为准。

2026-11-26 已同步 GitHub main 至 `8020036`，其中包含评测代码。

**评测程序和 B/C 适配器可从仓库获取。** 复算 160 题补测还需取得 2 号交付的预测。按 [样本清单](evaluation/samples/abc-followup-20261126/README.md) 导出参考答案，再使用评测程序。

| 必需材料 | Mac来源/仓库相对路径 | 用途 |
|---|---|---|
| 原始数据及许可 | `training_data_v1/`完整目录，含两个train、validation、test | 训练、按ID评测与数据来源核对 |
| 当前评测程序 | `evaluation/`完整目录、`requirements-evaluation*.txt` | 原评分程序及新增反馈/GEC/人评工具 |
| 评测回归测试 | `tests/test_scoring_evaluation.py`、`test_feedback_evaluation.py`、`test_correction_evaluation.py`、`test_bertscore_integration.py` | 可选依赖缺失可能跳过，不代表已实测所有功能 |
| 历史 20 条验证集复测 | `results/runs/member4_B_validation_smoke_20261120_qwen3_tuned/` | 原件、分任务输入/参考、报告、manifest |
| 代码审查材料 | `results/runs/member4_training_review_20261119/` | 两版附件副本、inference.py、复现证据、检查报告与修订版复核 |
| 最新4号训练/推理代码 | 需要4号确认是否还有更新；不要覆盖混淆旧版 | Windows实际训练依据 |
| A 官方权重与 B/C 适配器 | A 为官方 Qwen3-1.7B；B/C 通过 [仓库 Git LFS 模型目录](models/README.md) 获取 | 加载模型，复现生成 |
| C 训练数据、日志及抽样评测 | 核对包 `C-data-audit/`、`C-training/`、`ABC-comparison/` | 验收和复算实验 |
| 工作与交接记录 | `docs/member5/`、`docs/member2/task-handoff.md`、开发手册、反馈交接说明 | 实验约定与历史，旧模型描述以本次用户决定为准 |

不要拷贝Mac虚拟环境、API密钥或系统杂项；模型/训练数据可能通过单独文件或网盘交付，不要整个大目录暴力上传GitHub。handoff初次编写时仅产出文档；本次已将评测代码与文档整理为功能分支交付，但没有打包或转移模型权重和原始运行报告。

### 历史联调文件的身份校验（用于确认拿到同一份文件）

`pred_B_qwen3_val_tuned.jsonl` SHA-256：

`66d5171582506006a4b172f2aedcf044dfe4a5870e0020120eafdcaa191f6aeb`

本地`validation.jsonl` SHA-256：

`0e19b1c245d53862175aa4d82fdc8d73e1ac49ca06d53f8b6854f74d78b13b5a`

这只校验文件身份，不代表模型训练配置已验证。

## 11. 新对话的沟通方式

用户希望通俗、连贯、一个完整事项一个完整事项地推进：不要只列大量散点，也不要一下扔出大段复杂方案。每次说明“这一步在解决什么、做完看什么结果”。区分用户明确决定、实际证据和建议；不要一味附和，也不要把AI推测当成队友实际工作。

接手时先核对已有模型和评测材料，沿用同一批样本与评测规则。
