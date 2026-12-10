"""Safe HTML views for scores, authored annotations and sentence differences."""

import re
from difflib import SequenceMatcher
from html import escape

from inference.schema import DIMENSIONS

EMPTY_CARDS = '<div class="empty-report">未提供有效六维评分 · 不补造缺失分数</div>'
EMPTY_PREVIEW = '<div class="empty-report">生成报告后，在这里显示原文颜色标注。</div>'
ANNOTATION_LABELS = {"error": "拼写或明确语法错误", "improvement": "可选改进", "strength": "表达亮点"}


def timing_html(report):
    if not report or not report.get("timing"):
        return '<div class="timing-panel">生成后显示评分、反馈、纠错的耗时。</div>'
    timing = report["timing"]
    cards = []
    for task, label in (("scoring", "评分"), ("feedback", "反馈"), ("correction", "纠错")):
        seconds = timing["generation_seconds"].get(task)
        value = f"{seconds:.3f} 秒" if seconds is not None else "未执行生成"
        checked = timing["validation_seconds"].get(task)
        detail = f"结构校验 {checked:.4f} 秒" if checked is not None else ""
        cards.append(f'<div><span>{label}生成</span><strong>{value}</strong><small>{detail}</small></div>')
    note = "本地模型实际生成耗时" if timing["kind"] == "model_generation" else "当前为模拟或外部 JSON，仅测量本页处理与校验"
    load = timing.get("model_load_seconds")
    if load is not None:
        note += f" · 模型准备 {load:.3f} 秒"
    if timing.get("shared_call_seconds") is not None:
        note += f" · 模拟接口调用 {timing['shared_call_seconds']:.3f} 秒"
    return '<section class="timing-panel"><div class="timing-grid">' + ''.join(cards) + (
        f'</div><p>{note} · 本次总处理 {timing["total_seconds"]:.3f} 秒</p>'
        '<p>总处理含准备、生成与校验，浏览器排队及传输时间另计。</p></section>')

COLOR_LEGEND = '''<aside class="color-legend" aria-label="颜色说明">
  <strong>颜色说明</strong><div class="legend-items">
  <span><i class="legend-swatch annotation-error"></i>红色：单词拼写错误或明确语法错误</span>
  <span><i class="legend-swatch annotation-improvement"></i>黄色：可选改进</span>
  <span><i class="legend-swatch annotation-strength"></i>绿色：表达亮点</span>
  <span><i class="legend-swatch revision-changed"></i>蓝色：纠正后有改动的句子</span></div>
  <p>红色只标通过保守核验的出错词语，不是全篇检错。内容、逻辑和可选润色不标红；黄绿只选少量短语，其他建议列在下方。蓝色仅表示文本变化。未标色不代表没有问题。</p>
</aside>'''


def annotated_original(essay: str, annotations: list[dict] | None = None, model_report=None) -> str:
    """Annotations are authored fixture metadata, never inferred from LEAF text."""
    if not essay:
        return EMPTY_PREVIEW
    chunks, cursor = [], 0
    for item in sorted(annotations or [], key=lambda item: item["start"]):
        start, end, category = item["start"], item["end"], item["category"]
        if category not in ANNOTATION_LABELS or not (cursor <= start < end <= len(essay)):
            raise ValueError("样例标注类别、边界或重叠区间无效")
        chunks.append(escape(essay[cursor:start]))
        title = ANNOTATION_LABELS[category] + "：" + item["note"]
        chunks.append(f'<mark class="semantic-mark annotation-{category}" title="{escape(title, quote=True)}">'
                      f'{escape(essay[start:end])}</mark>')
        cursor = end
    chunks.append(escape(essay[cursor:]))
    note = "样例人工标注 · 鼠标移到色块上可查看原因。" if annotations else "当前作文没有人工颜色标注；不自动推断错误、改进点或亮点。"
    details = ''
    if model_report is not None:
        note = (f"本地模型标注 · 完成 {model_report['completed_chunks']}/{model_report['total_chunks']} 段 · "
                f"额外耗时 {model_report['generation_seconds']:.2f} 秒。引用已核对，判断请复核；鼠标移到色块可查看原因。")
        if not annotations:
            note += ' ' + model_report.get('empty_reason', '本次没有可显示的可靠标注，不强行凑颜色。')
        if model_report.get('errors'):
            note += ' 部分段落失败或未完成，未标色部分不代表没有问题。'
        if model_report.get('rejected'):
            note += f" 有 {len(model_report['rejected'])} 条候选未通过定位或保守核验，未用于上色。"
        if model_report.get('spelling_dictionary_available') is False:
            note += ' 拼写词表未加载，拼写红标暂不可用；语法核验仍会执行。'
        details = '<ul class="annotation-details">' + ''.join(
            '<li><strong>' + escape(ANNOTATION_LABELS[a['category']]) + '</strong> · ' +
            escape(essay[a['start']:a['end']]) + '：' + escape(a['note']) + '</li>' for a in annotations) + '</ul>'
        notes = model_report.get('notes', [])
        if notes:
            details += '<details class="annotation-other-notes"><summary>其他建议（未在原文上色，' + str(len(notes)) + '条）</summary><ul>' + ''.join(
                '<li>' + escape(item['quote']) + '：' + escape(item['note']) + '（' + escape(item['display_reason']) + '）</li>'
                for item in notes[:10]) + '</ul><p>仅显示前10条，完整记录可导出。</p></details>'
    return f'<article class="annotated-panel"><p class="annotation-note">{escape(note)}</p><div class="annotated-body">' + "".join(chunks) + '</div>' + details + '</article>'


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Approximate English sentence boundaries using final punctuation/newlines."""
    boundaries = [match.end() for match in re.finditer(r'''[.!?]+["'”’)]*(?=\s|$)|\n+''', text)]
    if not boundaries or boundaries[-1] != len(text):
        boundaries.append(len(text))
    spans, start = [], 0
    for end in boundaries:
        left = start
        while left < end and text[left].isspace():
            left += 1
        right = end
        while right > left and text[right - 1].isspace():
            right -= 1
        if left < right:
            spans.append((left, right))
        start = end
    return spans


def corrected_text_html(original: str, corrected: str) -> str:
    if not corrected:
        return ""
    before, after = sentence_spans(original), sentence_spans(corrected)
    matcher = SequenceMatcher(None, [original[a:b] for a, b in before],
                              [corrected[a:b] for a, b in after], autojunk=False)
    changed, deleted = set(), 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            changed.update(range(j1, j2))
        elif tag == "delete":
            deleted += i2 - i1
    chunks, cursor = [], 0
    for index, (start, end) in enumerate(after):
        chunks.append(escape(corrected[cursor:start]))
        sentence = escape(corrected[start:end])
        if index in changed:
            sentence = '<mark class="revision-changed" title="此句相较原文有改动">' + sentence + '</mark>'
        chunks.append(sentence)
        cursor = end
    chunks.append(escape(corrected[cursor:]))
    if original == corrected:
        note = "与原文一致，本次没有文本改动。"
    elif not changed and not deleted:
        note = "仅空白或段落布局发生变化，没有标记句子内容修改。"
    else:
        note = f"蓝底标出了 {len(changed)} 个有改动或新增的句子。"
        if deleted:
            note += f"另有 {deleted} 个原文句子被删除，请对照原文查看。"
    return '<article class="annotated-panel"><p class="annotation-note">' + note + '</p><div class="annotated-body">' + "".join(chunks) + '</div></article>'


def score_cards(scoring: dict | None) -> str:
    if scoring is None:
        return EMPTY_CARDS
    cards = []
    anchors = {
        'cohesion': ('内容联系松散，顺序难以跟随，缺少必要衔接。', '整体顺序基本清楚，部分过渡生硬或指代不够清晰。', '结构清晰，段落与观点衔接自然，指代明确。'),
        'syntax': ('句子结构单一或频繁残缺，影响理解。', '能使用简单句及部分复杂句，结构有一定变化。', '句式丰富，复杂结构运用灵活且清楚。'),
        'vocabulary': ('词汇范围有限，反复使用简单词，选词问题影响理解。', '词汇基本满足表达需要，偶有重复或选词不准。', '词汇丰富、准确，能表达细微含义。'),
        'phraseology': ('搭配、短语或习惯表达经常不自然，影响意思。', '常用搭配基本自然，部分表达生硬或不够贴切。', '搭配与短语自然、贴切，表达流畅。'),
        'grammar': ('语法错误频繁，如时态、主谓一致等，明显影响理解。', '基本语法大体正确，仍有错误但通常不妨碍理解。', '语法控制稳定，错误很少且不影响表达。'),
        'conventions': ('拼写、标点或大小写问题频繁，妨碍阅读。', '书写规范基本正确，存在少量拼写或标点问题。', '拼写、标点、大小写等规范准确，极少疏漏。'),
    }
    for key, label in DIMENSIONS.items():
        score = scoring["scores"][key]
        cards.append(
            f'<div class="score-card"><details><summary><span>{label}</span>'
            f'<strong>{score:g}<em> / 5</em></strong><span class="rubric-toggle">评分标准</span></summary>'
            '<div class="score-rubric">' + ''.join(f'<p><b>{n}分：</b>{escape(text)}</p>'
                for n, text in zip((1,3,5), anchors[key])) +
            '<p class="score-note">2分、4分及小数表示相邻水平之间的表现。这是维度标准的通俗说明，不是本篇得分的逐项解释。</p></div></details></div>'
        )
    return '<div class="score-grid">' + "".join(cards) + (
        '</div><p class="score-note">六维范围 1–5，保留原始小数；'
        '不取整、不截断、不另造综合分。点击每维分数旁的箭头展开评分标准，无需额外模型调用。</p>'
    )


def team_errors_html(essay: str, errors: list[dict]) -> str:
    """Show actual shared-interface edits without inventing a corrected essay."""
    rows = []
    for item in errors:
        exists = item["original"] in essay
        match = "引用存在（仍需人工核验）" if exists else "引用不在当前原文中，请核对固定模拟响应"
        rows.append('<section class="team-edit"><p><b>' + escape(item["type"]) + '</b> · ' + match + '</p>'
                    '<p><del>' + escape(item["original"]) + '</del> → <ins>' + escape(item["corrected"]) + '</ins></p>'
                    '<p>' + escape(item["explanation"]) + '</p></section>')
    return '<article class="annotated-panel"><h3>团队接口 · 局部修改建议</h3>' + (
        "".join(rows) if rows else '<p class="annotation-note">接口未提供局部建议。</p>'
    ) + '</article>'
