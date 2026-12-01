import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import configure_model_b
from web.app import initial_output_mode, LOCAL_MODE, TEAM_MODE


class ModelCDeploymentTests(unittest.TestCase):
    def test_c_defaults_to_real_model_and_self_test_remains_isolated(self):
        with patch.dict('os.environ', {}, clear=True):
            self.assertEqual(initial_output_mode({'model_group': 'C'}), LOCAL_MODE)
            self.assertEqual(initial_output_mode({'model_group': 'B'}), LOCAL_MODE)
            self.assertEqual(initial_output_mode(None), TEAM_MODE)
        with patch.dict('os.environ', {'PUYU_SELF_TEST': '1'}):
            self.assertEqual(initial_output_mode({'model_group': 'C'}), TEAM_MODE)

    def test_c_manifest_prevents_using_b_weights_under_c_label(self):
        public = configure_model_b.ROOT/'configs/web_model.json'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); base=root/'base'; adapter=root/'adapter'
            for p in (root/'configs', base, adapter): p.mkdir()
            (root/'configs/web_model.json').write_bytes(public.read_bytes())
            (base/'config.json').write_text('{"model_type":"qwen3"}')
            (base/'model.safetensors').write_bytes(b'base-fixture')
            (adapter/'adapter_config.json').write_text('{"base_model_name_or_path":"Qwen/Qwen3-1.7B"}')
            (adapter/'adapter_model.safetensors').write_bytes(b'C-fixture')
            runtime=root/'python.exe';runtime.write_bytes(b'')
            engine=root/'llama-server.exe';engine.write_bytes(b'')
            model=root/'model.gguf';model.write_bytes(b'gguf-fixture')
            proof=dict(model_group='B',adapter_sha256=hashlib.sha256(b'C-fixture').hexdigest(),
                gguf_sha256=hashlib.sha256(b'gguf-fixture').hexdigest(),quantized=False,precision='bfloat16')
            model.with_suffix('.provenance.json').write_text(json.dumps(proof))
            with patch.object(configure_model_b, 'ROOT', root):
                with self.assertRaisesRegex(ValueError, '不匹配'):
                    configure_model_b.configure(base,adapter,runtime,group='C',native_server=engine,native_model=model)
                self.assertFalse((root/'configs/web_model.local.json').exists())
                proof['model_group']='C'
                model.with_suffix('.provenance.json').write_text(json.dumps(proof))
                configure_model_b.configure(base,adapter,runtime,group='C',native_server=engine,native_model=model)
                written=json.loads((root/'configs/web_model.local.json').read_text(encoding='utf-8'))
                self.assertEqual(written['model_group'],'C')
                self.assertEqual(written['native_model_sha256'],proof['gguf_sha256'])


if __name__=='__main__':
    unittest.main()
