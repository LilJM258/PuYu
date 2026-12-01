# Web 集成与提交

按负责人最新要求，在 feat/member6-web 分支开发，先同步远程分支并合入最新 main，保留其他成员更新，仅整合本模块必要的文件。

## 当前真实模型接入

网页暂定使用 C（Qwen3-1.7B 加载 C 的 LoRA 适配器）。沿用已有分工，6 号负责把模型接到网页，1 号协调接口并验收。联调使用实际作文检查评分、反馈和纠错，以及生成失败时的提示。详见 [最终补测分工](member5/experiment-plan.md#最终补测分工)。

2026-12-01：6号已完成C接入，配置C后默认选择真实本地来源，保留B及原模拟回调。已执行实际C三任务、失败提示与桌面验收，详见[当前交付](member6-followup-20261201.md)。下面“共享文件”等段落保留为第一周历史集成说明，不代表当前model_pipeline仍不可修改或不能加载真实模型。

## 共享文件

- web/app.py：保留并适配主分支的 mock_generate_review 调用、六维评分和 process_essay 回调；扩展 Gradio 展示。
- inference/mock_api.py：使用主分支原文件，不替换、不重新定义函数。
- inference/model_pipeline.py、validator.py：本模块不修改，也不在启动时导入加载模型。
- 根 README、训练/合成代码和数据：保持主分支内容。
- 人工评价材料位于 evaluation/human，与自动评测模块并存。

## 验证

安装 requirements-web.txt 后运行 `python -m unittest discover -s tests -p "test_web_*.py" -v`。验证包括共享函数确实被调用、原始响应保留、错误状态、异常、未提供纠正全文、小数与越界结果，以及独立样例不冒充共享接口。

启动 `python run_web.py` 或 `python web/app.py`，按 README-web.md 执行浏览器检查。默认验证团队接口，另外检查展示样例的颜色和独立 JSON 输入。

## 提交

在验证和逐文件检查后执行 git add .、git commit、git push origin feat/member6-web。不得直接推 main。网络故障可重试，必要时仅补传实际修改的具体文件，不上传整个目录，不强制覆盖远端更新。

继续使用现有 PR #3，由负责人在网页或本地合入 main。保留已有上传和合并历史，不为处理本次集成而删除其他成员文件或重写仓库历史。

## 2026-11-09：自动评测依赖

反馈 BERTScore/Transformers 与当前 Web 的 huggingface-hub 版本要求冲突，使用独立评测环境，勿修改 Web 环境解决。说明见 [三任务评测](../evaluation/README.md)。人评模板由 feedback_review prepare 生成后填写，继续沿用 human/rubric.md v0.2，不改变网页输出接口。
