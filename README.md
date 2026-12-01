# 基于合成数据增强与知识蒸馏的英语作文智能批改系统

> **项目简介**：以 Qwen3-1.7B 为学生模型，通过合成数据增强、离线响应知识蒸馏和 QLoRA 多任务监督微调（SFT），开发英语作文智能批改系统，研究高质量合成反馈能否改善小参数模型的垂直领域适配能力。

## 开工前必读：当前模型与交接

**已决定统一使用官方 `Qwen/Qwen3-1.7B`。** A 是未经本项目微调的官方原版，B 和 C 从同一原版分别训练。本轮采用 A/B/C 三组，取消 D（筛选后教师数据对照）；旧 Qwen2.5-0.5B 仅作历史版本。先读 [模型迁移与入口状态](docs/model-migration.md)、[最新评测摘要](docs/member5/evaluation-status.md) 和 [Windows 交接](handoff.md)。格式跑通与评分质量改善分别验收。

## 反馈格式已统一为 LEAF

2026-12-01更新：已完成固定160题补测中30篇反馈的匿名AI裁判评价（90份中84有效、6失败空分，本批尚无真人抽查），并接入保留16位权重的模型C桌面工作台。详见[本轮交付与报告](docs/member6-followup-20261201.md)、[长文及速度实测](docs/member6-performance.md)。原始A/B/C正式评测协议与结果保持不变。

当前工程交付：已接入本地 Qwen3 模型 B，并提供“英语作文批改工作台”桌面窗口、任务耗时、报告导出与人工复核。详见 [6号系统交付](docs/member6-week34.md)、[A/B/C复现入口](docs/member5/abc-evaluation.md) 和 [评价执行说明](docs/human-evaluation.md)。2026-11-27按团队交付要求，将[B/C独立适配器目录](models/README.md)和[C实际训练数据](training_data_v1/README-C.md)通过Git LFS纳入仓库；官方基础模型仍从原来源获取。2026-11-30评价方案定稿为AI评价＋6号5份人工抽查，无第二位评价者；报告、配图及局限见[6号第五周材料](docs/member6-week5.md)。EXE、完整预测和逐条复核材料按内部交付归档。

**1、2、3、4、5、6 号请先读 [反馈格式与成员交接说明](docs/feedback-format-handoff.md)。** 教师反馈统一输出 `{"feedback":"一段英文反馈"}`，与 LEAF 使用相同任务指令；不要求拆分原文位置、改法或解释字段。3 号直接按新格式生成，6 号按新接口展示整段反馈。

## 📁 目录结构说明

```text
essay-review/
├── data/
│   ├── raw/          # 原始数据集（ELLIPSE / LEAF / W&I+LOCNESS）
│   ├── processed/    # 清洗、划分后的原始数据
│   └── synthetic/    # 教师模型合成的数据（未筛选/筛选后）
├── synthesis/        # 教师生成、质量筛选脚本
├── training/         # QLoRA、多任务 SFT、蒸馏训练代码
├── evaluation/       # 自动指标与人工评价脚本/表格
├── inference/        # 模型推理接口与输出校验
├── web/              # Gradio 网页前端代码
├── configs/          # Prompt 模板与训练超参数配置
├── results/          # 训练曲线、评测图表、典型案例
├── docs/             # 项目规范文档（数据Schema、接口定义等）
└── README.md
```

## 👥 团队分工

| 成员 | 岗位 | 核心职责 |
|---|---|---|
| **1 号** | 项目负责人 / 技术集成 | 技术路线、仓库规范、接口设计、模块集成、推理接口开发、报告统筹 |
| **2 号** | 数据处理与实验工程支持 | 数据清洗与划分；新增 C 数据混合程序、批量推理程序、评测图表与数据整理（2026-11-11 分工调整） |
| **3 号** | 数据合成与筛选 | 教师 API 调用、Prompt 设计、生成与质量筛选 |
| **4 号** | 基线模型训练 | 环境适配、QLoRA 训练、模型 B 调试与显存优化 |
| **5 号** | 知识蒸馏与自动评测 | C 训练验收、实验设计、MAE/RMSE/QWK 等自动评测 |
| **6 号** | Web 与反馈内容评审 | Gradio、系统测试和匿名 AI 裁判评测 |

## 🛠️ Git 协作规范（所有人必读）

为了保证项目顺利集成，请所有人严格遵守以下开发规范：

1. **分支管理**：绝对**不允许**直接在 `main` 分支上提交代码。所有人必须在自己的分支（如 `feat-data-processing`）上开发，完成后提交 Pull Request (PR)，由 1 号审查后合并。
2. **密钥安全**：**严禁**将大模型 API Key、Token 等敏感信息上传至 GitHub。请在本地使用 `.env` 文件配置，并确保 `.gitignore` 中包含了 `.env`。
3. **大文件处理**：**严禁**将模型权重（如 `.bin`, `.safetensors`）、大型数据集（如 `.csv`, `.jsonl`）直接推送到 GitHub。大文件请统一上传至网盘或使用 Git LFS，并在群内共享链接。
4. **提交信息**：Commit message 请尽量清晰（如：`feat: 添加数据清洗脚本`, `fix: 修复推理接口报错`）。

---
*更新时间：2026年10月30日*

## 教师反馈格式更新（2026-11-03）

新合成数据统一模仿 LEAF：`{"feedback":"一段英文反馈"}`，任务指令与 LEAF 一致。新配置为 `configs/deepseek_leaf.json` / `configs/teacher.leaf.example.json`，见 [合成模块说明](synthesis/README.md)。C 使用基础格式合格的教师反馈。本轮反馈内容质量由 6 号组织匿名 AI 裁判评测。旧细粒度批次保留为历史版本，不直接混入新训练。

训练与评测见 [5 号实验方案](docs/member5/experiment-plan.md) 和 [混合方案](docs/member5/data-mixing-plan.md)。当前 Web 和桌面已支持本地模型 B 及共享模拟接口。项目网页的演示模型仍按此前安排暂定 C，由 6 号负责接入，1 号协调和验收。

## 三任务评测（2026-11-09 开发，2026-11-20 交付功能分支）

评分使用 MAE/RMSE/QWK；反馈支持 ROUGE/BLEU、可选 BERTScore，以及兼容 6 号量表的人评/外部裁判记录汇总；纠错支持 ERRANT P/R/F0.5 的全文参考与已对齐 M2 两种入口。详见 [评测工具说明](evaluation/README.md)。反馈参考相似度不等于内容正确率，人工或外部裁判评分须独立核验；尚无付费裁判 API 自动调用。评测 BERTScore 环境应与 Gradio Web 环境分开。

## 2 号新增交接任务（2026-11-11）

5 号已把三项实现工作交给 2 号，优先顺序为：C 数据混合程序 → 批量推理程序 → 有评测结果后制作图表并整理数据。5 号保留实验设计、预算/采样口径确认、统一评测、C 训练验收与结果解释；3 号继续负责教师反馈生成与筛选。详细交付要求和合成数据可见进度见 [2 号交接单](docs/member2/task-handoff.md)。6 号已协助完成 C 的数据检查、正式训练和 A/B/C 抽样自动评测。B/C 适配器已通过 Git LFS 纳入仓库。见 [评测与模型交付摘要](docs/member5/evaluation-status.md)。

固定 160 题补测的自动评测已完成。A/B/C 各做 100 篇评分、30 篇反馈、30 篇纠错，其中纠错为验证集补测。6 号的反馈内容评审另行汇总。见 [自动评测结果](docs/member5/abc-followup-results-20261130.md)。

## 当前代码入口与取得方式（2026-11-26）

GitHub main 包含三任务评测工具。重跑生成时按 [模型目录](models/README.md) 准备官方基础模型和 B/C 适配器。

- `train_qlora.py`：main 带入的 Qwen3 训练入口，默认长度512；正式使用前核查过滤后各任务数量、实际训练batch的labels及启动参数。
- 根目录 `inference.py`：复用Qwen3加载与生成函数，已修正`--limit=-1`漏样本；默认仍读取test。验证及可续跑同条件比较使用`scripts/run_abc_evaluation.py`，显式冻结输入、版本和样本范围。
- `balance_data.py`：对原始评分分布做删减/复制的重采样脚本，**不是**2号的教师数据混合程序；其输出与原始数据版本、采样倍数须单独记录。
- `inference/model_pipeline.py`：当前Qwen3三任务本地接入口，支持B Adapter、任务校验、耗时和独立GPU进程；机器路径使用被Git忽略的本机配置。

跨电脑使用时，从团队交付包取得逐条运行记录，仓库提供 [不含作文原文的评测摘要](docs/member5/evaluation-status.md)。
