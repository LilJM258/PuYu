"""Gradio UI integrated with the repository's shared mock_generate_review API."""

import json
import os
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import gradio as gr

from inference.backend import (TEAM_EXAMPLE, TEAM_EXAMPLE_LABEL, call_team_mock,
                               examples, fixture_outputs, team_task_outputs)
from inference.schema import TASK_LABELS, check_essay, validate_tasks, MAX_MODEL_ESSAY_CHARS
from inference import model_pipeline
from inference.context import MAX_ESSAY_WORDS, count_words, load_model_config
from app_paths import writable_root
from web.human_review import review_context, save_rating
from web.presentation import (COLOR_LEGEND, EMPTY_CARDS, EMPTY_PREVIEW,
                              annotated_original, corrected_text_html, score_cards, team_errors_html,
                              timing_html)

TEAM_MODE = "团队模拟接口（1号）"
MOCK_MODE = "展示样例（非接口）"
JSON_MODE = "接口 JSON 联调"
LOCAL_MODE = "本地模型（Qwen）"
MODEL_EXAMPLE_LABEL = "本地模型试用（实时生成，无预置答案）"


def model_profile():
    try:
        config = load_model_config()
        limit = config.get("max_essay_words", MAX_ESSAY_WORDS)
        return config, (f"本机配置：模型 {config['model_group']} · {config['model_id']} · "
                        f"输入保护上限 {limit} 词 · 整篇评分/反馈仍按token预算校验 · 真实结果与失败均可导出。")
    except (OSError, ValueError) as exc:
        return None, f"本地模型配置尚不可用：{exc}"


def submit_human_rating(*values):
    try:
        return save_rating(*values)
    except (ValueError, TypeError) as exc:
        raise gr.Error(str(exc)) from exc


def empty_outputs(status="等待操作：载入样例或输入作文，再生成批改报告。"):
    return status, EMPTY_CARDS, "", "", "", None


def review(essay, mode=TEAM_MODE, scoring_json="", feedback_json="", correction_json="", requested_tasks=None, include_annotations=False):
    selected_group = mode[-1] if mode in ('模型 A', '模型 B', '模型 C') else None
    if selected_group:
        mode = LOCAL_MODE
    started = perf_counter()
    team_report = None
    model_report = None
    call_seconds = None
    validation_seconds = {}
    try:
        if mode == LOCAL_MODE:
            config = load_model_config(selected_group) if selected_group else load_model_config()
            check_essay(essay, max_words=config['max_essay_words'], max_chars=MAX_MODEL_ESSAY_CHARS)
        else:
            check_essay(essay)
        if mode == TEAM_MODE:
            call_started = perf_counter()
            team_report = call_team_mock(essay)
            call_seconds = perf_counter() - call_started
            raw = team_task_outputs(team_report)
        elif mode == LOCAL_MODE:
            if requested_tasks is not None and not requested_tasks:
                raise ValueError("请至少选择一个本地模型任务。")
            model_report = (model_pipeline.generate_review(essay, tasks=requested_tasks, include_annotations=include_annotations, model_group=selected_group)
                            if selected_group else model_pipeline.generate_review(essay, tasks=requested_tasks, include_annotations=True)
                            if include_annotations else model_pipeline.generate_review(essay, tasks=requested_tasks))
            raw = model_report["raw_outputs"]
        elif mode == MOCK_MODE:
            raw = fixture_outputs(essay)
        elif mode == JSON_MODE:
            raw = dict(scoring=scoring_json, feedback=feedback_json, correction=correction_json)
        else:
            raise ValueError("请选择有效的输出来源。")
        accepted, errors = {}, {}
        for task, answer in raw.items():
            validation_started = perf_counter()
            valid, invalid = validate_tasks({task: answer})
            validation_seconds[task] = perf_counter() - validation_started
            accepted.update(valid)
            errors.update(invalid)
        if model_report is not None:
            errors.update(model_report["task_errors"])
            for task in errors:
                accepted.pop(task, None)
    except (ValueError, TypeError) as exc:
        output = list(empty_outputs(f"无法生成报告，已清空结果。{exc}"))
        if team_report is not None:
            output[-1] = {"source": "inference.mock_api.mock_generate_review", "raw_team_report": team_report,
                          "error": str(exc), "is_mock": True}
        return tuple(output)
    if not accepted and not errors:
        return empty_outputs("未提供任务输出。JSON 联调时至少填写评分、反馈或纠错中的一项。")
    parts = [label + ("：结构通过" if task in accepted else "：校验失败（该任务已清空）"
                     if task in errors else "：未提供") for task, label in TASK_LABELS.items()]
    prefixes = {TEAM_MODE: "团队模拟接口 · 已调用 1 号 mock_generate_review；固定演示响应，非真实批改",
                MOCK_MODE: "模拟输出 · 展示样例预设结果，不调用团队接口",
                JSON_MODE: "外部 JSON 联调 · 请人工确认与当前作文对应",
                LOCAL_MODE: "本地 Qwen 实际生成 · 原始输出和失败均保留"}
    status = prefixes[mode] + "\n" + "；".join(parts)
    if errors:
        status += "\n" + "；".join(f"{TASK_LABELS[k]}：{v}" for k, v in errors.items())
    report = {"schema_version": "web-0.5", "essay": essay, "is_mock": mode in (TEAM_MODE, MOCK_MODE),
              "generated_at": datetime.now(timezone.utc).isoformat(), "word_count": count_words(essay),
              "source": "inference.mock_api.mock_generate_review" if mode == TEAM_MODE else
                        "inference.model_pipeline.generate_review" if mode == LOCAL_MODE else
                        "display_fixture" if mode == MOCK_MODE else "task_json",
              "valid_outputs": accepted, "errors": errors, "raw_outputs": raw}
    report["timing"] = {
        "kind": "model_generation" if mode == LOCAL_MODE else "display_processing",
        "generation_seconds": {task: model_report["task_metrics"].get(task, {}).get("generation_seconds")
                               if model_report else None for task in TASK_LABELS},
        "validation_seconds": validation_seconds, "shared_call_seconds": call_seconds,
        "model_load_seconds": model_report["timings"]["model_load_seconds"] if model_report else None,
        "total_seconds": perf_counter() - started,
    }
    if model_report is not None:
        report["model_report"] = model_report
        if 'annotation_report' in model_report:
            report['annotation_report'] = model_report['annotation_report']
            annotation = report['annotation_report']
            status += (f"\n三色标注：{len(annotation['annotations'])}处，完成 "
                       f"{annotation['completed_chunks']}/{annotation['total_chunks']} 段；"
                       f"跳过 {len(annotation.get('rejected', []))} 条无法可靠定位的引用。")
            if annotation.get('errors'):
                status += '\n三色标注部分失败或未完成，请查看原文标注区与导出记录。'
        group = model_report["model_info"]["model_group"]
        status += f"\n实际模型组别 {group}，请结合原始输出核验批改质量。"
        plan = model_report.get('context', {}).get('correction', {})
        if plan.get('strategy') == 'segmented':
            status += f"\n长文纠错按{plan['chunk_count']}段处理；仅全部段落成功时展示完整纠正全文，逐段原始回答可导出。"
    edits_html = ""
    correction_html = corrected_text_html(essay, accepted.get("correction", {}).get("corrected_text", ""))
    if team_report is not None:
        report["raw_team_report"] = team_report
        edits = team_report.get("errors", [])
        edits_html = team_errors_html(essay, edits)
        unmatched = sum(item["original"] not in essay for item in edits)
        if unmatched:
            status += f"\n有 {unmatched} 条接口引用不在当前原文中；固定模拟响应不保证适用于任意作文。"
        if "corrected_text" not in team_report:
            correction_html = '<div class="empty-report">团队接口未提供 corrected_text；下方展示实际返回的局部建议，不补造纠正全文。</div>'
    report["timing"]["total_seconds"] = perf_counter() - started
    return (status, score_cards(accepted.get("scoring")), accepted.get("feedback", {}).get("feedback", ""),
            correction_html, edits_html, report)


def input_summary(essay, mode):
    words = count_words(essay)
    config, _ = model_profile() if mode == LOCAL_MODE else (None, "")
    limit = config.get("max_essay_words", MAX_ESSAY_WORDS) if config else MAX_ESSAY_WORDS
    message = f"当前 {words} / {limit} 词 · 缩写与连字符词各计一词"
    if words > limit:
        message += "。已超过上限，请缩短后生成，原文会完整保留。"
    elif essay and mode == LOCAL_MODE:
        if config.get('correction_chunk_words') and words > config['correction_chunk_words']:
            message += '\n长文纠错自动分段，耗时随字数增长；可先只选评分和反馈。'
            if config.get('max_review_seconds'):
                message += f"整次处理最长{config['max_review_seconds'] / 60:g}分钟，超时保留失败与已生成内容。"
        try:
            plans = model_pipeline.inspect_context(essay, cached_only=True)
            if plans is None:
                message += "\n提交时会使用真实 tokenizer 校验输入和预留输出的 tokens，首次使用需准备模型。"
            else:
                details = [f"{TASK_LABELS[t]}" + (f"分{p['chunk_count']}段，单段最大" if p.get('strategy') == 'segmented' else '')
                           + f"输入 {p['input_tokens']} + 预留 {p['reserved_output_tokens']} / {p['context_tokens']} tokens"
                           + ("（超限）" if not p["fits"] else "") for t, p in plans.items()]
                message += "\n" + "；".join(details)
        except (ValueError, OSError) as exc:
            message += "\n" + str(exc)
    return '<div class="input-limit">' + escape(message).replace("\n", "<br>") + '</div>'


def export_report(report):
    if not report:
        raise gr.Error("请先生成一份报告。")
    folder = writable_root() / "results/web_week2"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"review-{uuid4().hex}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def process_essay(essay_text):
    """Preserve main's public callback and its (rendered report, JSON) contract."""
    result = review(essay_text, TEAM_MODE)
    report = result[-1]
    if report is None or "error" in report:
        return result[0], json.dumps(report.get("raw_team_report"), ensure_ascii=False) if report else None
    rendered = '<p>' + escape(result[0]) + '</p>' + result[1] + '<p>' + escape(result[2]) + '</p>' + result[4]
    return rendered, json.dumps(report["raw_team_report"], ensure_ascii=False, indent=2)


def original_preview(essay, mode=MOCK_MODE):
    item = next((item for item in examples() if item["essay"] == essay), None) if mode == MOCK_MODE else None
    return annotated_original(essay, item.get("annotations", []) if item else [])


def invalidate_input(essay, mode):
    return (*empty_outputs("输入已变更，请重新生成报告。"), original_preview(essay, mode))


def completed_preview(report, essay, mode):
    if report and report.get('essay') == essay and 'annotation_report' in report:
        annotation = report['annotation_report']
        return annotated_original(essay, annotation['annotations'], model_report=annotation)
    return original_preview(essay, mode)


def load_example(label):
    if label == MODEL_EXAMPLE_LABEL:
        return TEAM_EXAMPLE, "", "", "", LOCAL_MODE, *empty_outputs(
            "本地模型试用作文已载入；点击生成后才会实际调用模型，没有预置答案。")
    if label == TEAM_EXAMPLE_LABEL:
        return TEAM_EXAMPLE, "", "", "", TEAM_MODE, *empty_outputs("接口示例已载入，生成报告将实际调用 1 号模拟接口。")
    item = next(item for item in examples() if item["label"] == label)
    raw = item["responses"]
    return (item["essay"], *(json.dumps(raw.get(task), ensure_ascii=False, indent=2)
            if task in raw else "" for task in TASK_LABELS), MOCK_MODE,
            *empty_outputs("展示样例已载入；结果和颜色仅用于页面演示，不代表接口输出。"))


def clear_all():
    return "", "", "", "", *empty_outputs("输入和报告已清空。")


def launch_options():
    return {"theme": gr.themes.Soft(primary_hue="teal", secondary_hue="slate", neutral_hue="slate",
                font=["Microsoft YaHei", "Segoe UI", "sans-serif"], font_mono=["Consolas", "monospace"]),
            "css": (ROOT / "web/style.css").read_text(encoding="utf-8"), "footer_links": []}


def initial_output_mode(config):
    configured = bool(config and config['model_group'] in ('B', 'C'))
    return LOCAL_MODE if configured and not os.environ.get('PUYU_SELF_TEST') else TEAM_MODE


def build_app():
    config, _ = model_profile()
    default_group = config['model_group'] if config and config['model_group'] in ('A','B','C') else 'A'
    with gr.Blocks(title="英语作文批改工作台", analytics_enabled=False) as demo:
        gr.HTML('<header class="hero"><h1>英语作文批改工作台</h1><p>输入作文 · 六维评分 · 反馈与纠错</p></header>')
        with gr.Tabs():
            with gr.Tab("批改工作台"):
                gr.Markdown("### 01 / 作文输入")
                mode = gr.Radio(['模型 A', '模型 B', '模型 C'], value='模型 '+default_group, label="输出来源", elem_id="output-mode")
                gr.Markdown("A：原始模型；B：原始数据微调；C：加入教师数据微调。首次加载或切换模型需要准备时间。")
                essay = gr.Textbox(label="英文作文", lines=9, max_lines=25, placeholder="在这里粘贴或输入作文…", elem_id="essay-input")
                length_info = gr.HTML(input_summary('', LOCAL_MODE), elem_id="input-limit")
                requested_tasks = gr.CheckboxGroup([(label, task) for task,label in TASK_LABELS.items()], value=list(TASK_LABELS), label="生成内容", elem_id="model-tasks")
                include_annotations = gr.Checkbox(value=True, label="同时生成原文三色标注（增加生成时间）", elem_id="enable-annotations")
                scoring_json, feedback_json, correction_json = (gr.State('') for _ in range(3))
                submit = gr.Button("生成批改报告", variant="primary", elem_id="review-button")
                clear = gr.Button("清空")
                gr.Markdown("长作文不截断；超出上下文预算或生成失败时会提示，并保留可导出的失败记录。")
                status = gr.Textbox(value="输入作文并生成报告。", label="处理状态", lines=3, interactive=False, elem_id="report-status")
                timings = gr.HTML(timing_html(None), elem_id="generation-timing")
                gr.Markdown("### 02 / 六维评分")
                cards = gr.HTML(EMPTY_CARDS, elem_id="scores")
                gr.Markdown("### 03 / 总体反馈")
                feedback = gr.Textbox(label="反馈内容", lines=8, interactive=False, elem_id="feedback-output")
                gr.Markdown("### 04 / 原文标注")
                gr.HTML(COLOR_LEGEND, elem_id="color-legend")
                original_marks = gr.HTML(EMPTY_PREVIEW, elem_id="original-annotations")
                gr.Markdown("### 05 / 完整纠正文本")
                correction = gr.HTML(elem_id="correction-output")
                edits = gr.HTML(elem_id="team-edits")
                export_button = gr.Button("导出本次报告")
                report_file = gr.File(label="批改记录 JSON", interactive=False)
                with gr.Accordion("查看原始结果与失败记录", open=False):
                    report_json = gr.JSON(label="结构化报告", elem_id="report-json")
                outputs = [status, cards, feedback, correction, edits, report_json]
                inputs = [essay, mode, scoring_json, feedback_json, correction_json, requested_tasks, include_annotations]
                controls = [essay, mode, requested_tasks, include_annotations, clear, submit]
                running = submit.click(lambda: [gr.update(interactive=False) for _ in controls]+[None], outputs=[*controls, report_file], queue=False)
                finished = running.then(review, inputs, outputs, api_name="review", concurrency_limit=1)
                finished.then(lambda: [gr.update(interactive=True) for _ in controls], outputs=controls, queue=False)
                report_json.change(timing_html, report_json, timings, queue=False)
                finished.then(completed_preview, [report_json, essay, mode], original_marks, queue=False)
                report_json.change(completed_preview, [report_json, essay, mode], original_marks, queue=False)
                export_button.click(export_report, report_json, report_file, api_name="export_report")
                clear.click(clear_all, outputs=[essay, scoring_json, feedback_json, correction_json, *outputs], api_name="clear_all")
                for component in (essay, mode, requested_tasks, include_annotations):
                    component.change(invalidate_input, inputs=[essay, mode], outputs=[*outputs, original_marks], queue=False)
                    component.change(lambda: None, outputs=report_file, queue=False)
                for component in (essay, mode):
                    component.change(lambda text: input_summary(text, LOCAL_MODE), essay, length_info, queue=False)
            with gr.Tab("人工反馈评价", render_children=True) as human_tab:
                gr.Markdown("### 当前反馈人工复核\n先在批改工作台生成真实模型反馈。四项质量评分由评价者填写，与作文的六维分数分别管理。此页会显示模型来源，属于署名系统复核；正式双人盲评使用独立匿名材料。")
                with gr.Column():
                    review_essay = gr.Textbox(label="本次作文", lines=8, interactive=False, elem_id="review-essay")
                    review_feedback = gr.Textbox(label="本次反馈 / 失败原始输出", lines=8, interactive=False, elem_id="review-feedback")
                rater = gr.Textbox(label="评价者编号", placeholder="例如 reviewer-01")
                with gr.Column():
                    accuracy = gr.Number(label="问题识别准确性（1–5）", value=None)
                    specificity = gr.Number(label="建议具体性（1–5）", value=None)
                    validity = gr.Number(label="修改有效性（1–5；不适用可留空）", value=None)
                    faithfulness = gr.Number(label="忠实于原文（1–5）", value=None)
                evidence = gr.Textbox(label="原文与反馈证据 / 不适用或失败说明", lines=4)
                claims = gr.Code(label="逐项判断（可选 JSON 数组）", value="[]", language="json", lines=4)
                gr.Markdown('逐项判断示例：`[{"judgment":"valid","evidence":"原文与反馈引用","reason":"判断理由"}]`。尚未判断时保留 `[]`，不自动推断虚构比例。')
                save_review = gr.Button("保存人工复核记录", elem_id="save-human-review")
                review_file = gr.File(label="下载人工复核 JSONL", interactive=False)
                review_status = gr.Textbox(label="复核状态", value=review_context(None)[-1], interactive=False)
                human_outputs = [review_essay, review_feedback, accuracy, specificity, validity, faithfulness,
                                 evidence, claims, review_file, review_status]
                report_json.change(review_context, report_json, human_outputs, queue=False)
                finished.then(review_context, report_json, human_outputs, queue=False,
                              api_visibility="undocumented")
                human_tab.select(lambda report: review_context(report)[:2], report_json,
                                 [review_essay, review_feedback], queue=False,
                                 api_visibility="undocumented")
                save_review.click(submit_human_rating,
                    [report_json, rater, accuracy, specificity, validity, faithfulness, evidence, claims],
                    [review_file, review_status], api_name="save_human_review")
                gr.Markdown((ROOT / "evaluation/human/rubric.md").read_text(encoding="utf-8"))
            with gr.Tab("使用说明"):
                gr.Markdown("选择模型 A、B 或 C，输入作文后生成报告。六维分数保留小数；点击分数旁箭头查看1、3、5分的标准说明，不额外调用模型。红色仅标通过离线拼写或保守语法规则核验的出错词语；可选语法点、偏题及文体问题不标红，未标色不代表无错误，黄色表示可选改进，绿色表示亮点；蓝色表示纠正文本中有改动的句子。三色判断仍可能有误，可查看原因复核。原始输出、模型身份、计时和失败记录可随报告导出。")
        gr.HTML('<footer class="lab-footer">ESSAY LAB · 分任务推理与人工评价 / 演示样例单独标记</footer>')
    return demo


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app().queue(max_size=16).launch(server_name="127.0.0.1", server_port=args.port,
        share=False, inbrowser=False, run_history=False, **launch_options())
