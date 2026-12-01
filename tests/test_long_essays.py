import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from inference.context import (MAX_MODEL_WORDS, context_plan, correction_chunks,
                               count_words, load_model_config)
from inference.schema import check_essay, MAX_MODEL_ESSAY_CHARS
from inference import model_pipeline
from web.app import LOCAL_MODE, review


class Tokenizer:
    chat_template = None

    def encode(self, text, **kwargs):
        return list(range(len(text.split())))


def config():
    c = deepcopy(load_model_config())
    c.update(context_tokens=4096, max_essay_words=20000, correction_chunk_words=250,
             adaptive_correction_budget=True, max_review_seconds=1800)
    c['max_new_tokens'] = dict(scoring=192, feedback=768, correction=1024)
    c.pop('runtime_python', None)
    return c


class LongEssayTests(unittest.TestCase):
    def test_splits_preserve_every_character_and_word_order(self):
        essay = '\n\t' + ('A student learns carefully.  ' * 80) + '\n\n' + ('Another class reads books.\n' * 80) + '  '
        chunks = correction_chunks(essay, 250)
        self.assertEqual(''.join(chunks), essay)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < count_words(c) <= 250 for c in chunks))

    def test_no_sentence_boundary_and_single_large_paragraph(self):
        essay = '  ' + 'word\t' * 1501
        chunks = correction_chunks(essay, 250)
        self.assertEqual(''.join(chunks), essay)
        self.assertEqual(sum(count_words(c) for c in chunks), 1501)
        self.assertTrue(all(count_words(c) <= 250 for c in chunks))

    def test_short_essay_stays_single_task(self):
        c = config()
        p = context_plan('A short essay.', Tokenizer(), c, ['correction'])['correction']
        self.assertNotIn('strategy', p)
        self.assertEqual(p['reserved_output_tokens'], 256)

    def test_long_correction_can_fit_when_whole_scoring_does_not(self):
        c = config();c['context_tokens'] = 1024
        p = context_plan('word ' * 2000, Tokenizer(), c, ['scoring', 'correction'])
        self.assertFalse(p['scoring']['fits'])
        self.assertTrue(p['correction']['fits'])
        self.assertEqual(p['correction']['strategy'], 'segmented')
        self.assertEqual(p['correction']['chunk_count'], 8)

    def test_successful_chunks_preserve_separators_and_raw_answers(self):
        essay = ('Students prefer lessons.\n' * 120) + '\n\nThe end.  '
        c = config();p = context_plan(essay, Tokenizer(), c, ['correction'])['correction']

        def generate(text, task, *unused):
            return json.dumps({'corrected_text': text}), dict(generation_seconds=.2, input_tokens=100,
                output_tokens=100, hit_output_limit=False, stopped_early=False)

        with patch('inference.model_pipeline._generate_one', side_effect=generate):
            raw, metrics, records, error = model_pipeline._segmented_correction(
                essay, p, Tokenizer(), None, None, c, None)
        self.assertIsNone(error)
        self.assertEqual(json.loads(raw)['corrected_text'], essay)
        self.assertEqual(metrics['completed_chunks'], len(records))
        self.assertTrue(all('raw_output' in r for r in records))

    def test_one_failed_chunk_never_becomes_a_complete_corrected_essay(self):
        essay = 'word ' * 700;c = config()
        p = context_plan(essay, Tokenizer(), c, ['correction'])['correction']
        calls = []

        def generate(text, task, *unused):
            calls.append(text)
            raw = json.dumps({'corrected_text': text}) if len(calls) == 1 else '{broken'
            return raw, dict(generation_seconds=.2, input_tokens=100, output_tokens=100,
                             hit_output_limit=False, stopped_early=False)

        with patch('inference.model_pipeline._generate_one', side_effect=generate):
            raw, metrics, records, error = model_pipeline._segmented_correction(
                essay, p, Tokenizer(), None, None, c, None)
        self.assertIn('第2/3段失败', error)
        self.assertIn('{broken', raw)
        self.assertEqual(metrics['completed_chunks'], 1)
        self.assertEqual(len(records), 2)

    def test_severe_omission_is_not_accepted_as_full_correction(self):
        essay = 'word ' * 600;c = config()
        p = context_plan(essay, Tokenizer(), c, ['correction'])['correction']
        with patch('inference.model_pipeline._generate_one', return_value=(
                '{"corrected_text":"A brief summary."}', dict(generation_seconds=.1, input_tokens=100,
                output_tokens=10, hit_output_limit=False, stopped_early=False))):
            _, metrics, _, error = model_pipeline._segmented_correction(essay, p, Tokenizer(), None, None, c, None)
        self.assertIn('遗漏', error)
        self.assertEqual(metrics['completed_chunks'], 0)

    def test_global_time_limit_prevents_more_model_calls(self):
        c = config();p = context_plan('word ' * 600, Tokenizer(), c, ['correction'])['correction']
        with patch('inference.model_pipeline._generate_one') as generate:
            _, _, _, error = model_pipeline._segmented_correction('word ' * 600, p, Tokenizer(), None, None, c, 0)
        generate.assert_not_called()
        self.assertIn('总时间上限', error)

    def test_local_ui_accepts_long_essay_and_preserves_original_on_error(self):
        text = 'word ' * 1000
        with patch('web.app.load_model_config', return_value=config()), \
                patch('web.app.model_pipeline.generate_review', side_effect=ValueError('测试停止，未实际加载模型')) as call:
            result = review(text, LOCAL_MODE)
        call.assert_called_once_with(text, tasks=None)
        self.assertIn('测试停止', result[0])

    def test_hard_input_safety_limit_without_changing_legacy_limit(self):
        check_essay('word ' * 1000, max_words=MAX_MODEL_WORDS, max_chars=MAX_MODEL_ESSAY_CHARS)
        with self.assertRaises(ValueError):
            check_essay('word ' * 1000)
        with self.assertRaises(ValueError):
            check_essay('word ' * (MAX_MODEL_WORDS + 1), max_words=MAX_MODEL_WORDS, max_chars=MAX_MODEL_ESSAY_CHARS)


if __name__ == '__main__':
    unittest.main()
