import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from inference.context import load_model_config
from web.presentation import score_cards
from inference.schema import DIMENSIONS

class SelectionTests(unittest.TestCase):
    def test_missing_model_does_not_fall_back_to_default(self):
        with self.assertRaisesRegex(ValueError, '尚未配置'):
            load_model_config('B')

    def test_profile_selects_real_paths_without_mutating_disk(self):
        original=Path(os.environ['PUYU_MODEL_CONFIG']).read_text(encoding='utf-8')
        config=json.loads(original)
        config['model_profiles']={'B': dict(model_group='B',model_path='models/B-base',adapter_path='models/B')}
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'config.json';p.write_text(json.dumps(config),encoding='utf-8')
            with patch.dict(os.environ,PUYU_MODEL_CONFIG=str(p)):
                selected=load_model_config('B')
                self.assertEqual(selected['model_group'],'B')
                self.assertTrue(selected['adapter_path'].endswith(str(Path('models/B'))))
                self.assertEqual(json.loads(p.read_text())['model_group'],config['model_group'])

    def test_each_score_has_closed_anchors_without_generation(self):
        html=score_cards(dict(scores={key:3.5 for key in DIMENSIONS}))
        self.assertEqual(html.count('<details>'),6)
        self.assertEqual(html.count('1分：'),6)
        self.assertEqual(html.count('3分：'),6)
        self.assertEqual(html.count('5分：'),6)
        self.assertNotIn('<details open',html)
