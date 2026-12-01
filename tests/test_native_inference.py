import unittest
from unittest.mock import patch

from inference.llama_backend import NativeClient, NativeTokenizer


class NativeProtocolTests(unittest.TestCase):
    def test_chat_template_disables_thinking_and_preserves_source(self):
        tokenizer = object.__new__(NativeTokenizer)
        prompt = tokenizer.apply_chat_template([dict(role='user', content='Task\n\nEssay.  ')],
            enable_thinking=False, add_generation_prompt=True)
        self.assertIn('Essay.  <|im_end|>', prompt)
        self.assertTrue(prompt.endswith('<think>\n\n</think>\n\n'))
        with self.assertRaises(ValueError):
            tokenizer.apply_chat_template([dict(role='user', content='Essay')], enable_thinking=True)

    def test_output_limit_is_reported_instead_of_accepting_partial_json(self):
        client = object.__new__(NativeClient)
        response = dict(content='{"feedback":"unfinished', tokens_predicted=32,
                        stop_type='limit', timings={})
        with patch.object(client, 'request', side_effect=[dict(tokens=[1, 2, 3]), response]) as request:
            raw, metrics = client.generate('prompt', 'feedback',
                dict(max_new_tokens=dict(feedback=32), max_time_seconds=60))
        self.assertEqual(raw, response['content'])
        self.assertTrue(metrics['hit_output_limit'])
        self.assertFalse(metrics['stopped_early'])
        self.assertEqual(metrics['input_tokens'], 3)
        self.assertEqual(request.call_args.args[1]['n_predict'], 32)

    def test_normal_eos_and_unknown_stop_are_distinguished(self):
        client = object.__new__(NativeClient)
        for stop, early in [('eos', False), ('word', False), ('unknown', True)]:
            with self.subTest(stop=stop), patch.object(client, 'request', side_effect=[
                    dict(tokens=[1]), dict(content='{}', tokens_predicted=2, stop_type=stop)]):
                _, metrics = client.generate('prompt', 'scoring',
                    dict(max_new_tokens=dict(scoring=192), max_time_seconds=60))
                self.assertEqual(metrics['stopped_early'], early)


if __name__ == '__main__':
    unittest.main()
