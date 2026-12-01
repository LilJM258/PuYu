"""Write ignored local source/desktop configuration for delivered Qwen3 B/C."""
import argparse
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def configure(base, adapter, runtime, desktop=None, *, context_tokens=16384, max_words=10000,
              native_server=None, native_model=None, group='B'):
    if group not in ('B', 'C'):
        raise ValueError('仅支持已交付的B/C模型组别。')
    if type(context_tokens) is not int or not 2048 <= context_tokens <= 32768:
        raise ValueError('context_tokens必须在2048–32768之间。')
    if type(max_words) is not int or not 300 <= max_words <= 20000:
        raise ValueError('max_words必须在300–20000之间。')
    base, adapter, runtime = [Path(value).resolve() for value in (base, adapter, runtime)]
    metadata = json.loads((adapter/'adapter_config.json').read_text(encoding='utf-8'))
    if metadata.get('base_model_name_or_path') != 'Qwen/Qwen3-1.7B':
        raise ValueError('Adapter 基础模型与官方 Qwen3-1.7B 不一致。')
    if json.loads((base/'config.json').read_text(encoding='utf-8')).get('model_type') != 'qwen3':
        raise ValueError('基础权重配置不是 Qwen3。')
    if not runtime.is_file() or not (adapter/'adapter_model.safetensors').is_file():
        raise ValueError('缺少 Python 推理环境或 Adapter 权重。')
    index = base/'model.safetensors.index.json'
    if index.is_file():
        weights = set(json.loads(index.read_text())['weight_map'].values())
    else:
        weights = {'model.safetensors'}
    if not (base/'config.json').is_file() or not all((base/name).is_file() for name in weights):
        raise ValueError('基础模型权重目录不完整。')
    config = json.loads((ROOT/'configs/web_model.json').read_text(encoding='utf-8'))
    config.update(model_group=group, model_path=str(base), adapter_path=str(adapter),
                  device='cuda', context_tokens=context_tokens, max_essay_words=max_words,
                  max_new_tokens={'scoring': 192, 'feedback': 768, 'correction': 1024},
                  correction_chunk_words=250, adaptive_correction_budget=True,
                  prefill_chunk_tokens=512,
                  gpu_memory_fraction=.8,
                  merge_adapter_for_inference=True, persistent_worker=True,
                  max_time_seconds=600, max_review_seconds=1800,
                  runtime_python=str(runtime), worker_path=str(ROOT/'scripts/model_worker.py'))
    if native_server or native_model:
        if not native_server or not native_model:
            raise ValueError('16位加速模式必须同时提供引擎和GGUF模型。')
        server, model = Path(native_server).resolve(), Path(native_model).resolve()
        if not server.is_file() or not model.is_file():
            raise ValueError('16位加速引擎或GGUF模型不存在。')
        with model.open('rb') as stream:
            model_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        proof_path = model.with_suffix('.provenance.json')
        if group == 'C' and not proof_path.is_file():
            raise ValueError('模型C的GGUF缺少来源清单，不能确认它对应C适配器。')
        if proof_path.is_file():
            proof = json.loads(proof_path.read_text(encoding='utf-8'))
            adapter_hash = hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
            if (proof.get('model_group') != group or proof.get('adapter_sha256') != adapter_hash
                    or proof.get('gguf_sha256') != model_hash or proof.get('quantized') is not False
                    or proof.get('precision') != 'bfloat16'):
                raise ValueError('GGUF来源、模型组别、16位精度或适配器指纹不匹配。')
        config.update(inference_engine='llama_cpp', native_server_path=str(server),
                      native_model_path=str(model), native_model_sha256=model_hash,
                      native_version='b12774')
    output = ROOT/'configs/web_model.local.json'
    output.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    outputs = [str(output)]
    if desktop:
        desktop = Path(desktop).resolve()
        worker = desktop/'backend/scripts/model_worker.py'
        if not worker.is_file():
            raise ValueError('桌面版未包含后台源码，请先重新打包。')
        desktop_config = dict(config, worker_path=str(worker))
        target = desktop/'configs/web_model.local.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(desktop_config, ensure_ascii=False, indent=2), encoding='utf-8')
        outputs.append(str(target))
    return outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-model', required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--python-path', required=True)
    parser.add_argument('--desktop-dir')
    parser.add_argument('--context-tokens', type=int, default=16384)
    parser.add_argument('--max-words', type=int, default=10000)
    parser.add_argument('--native-server')
    parser.add_argument('--native-model')
    parser.add_argument('--model-group', choices=['B', 'C'], default='B')
    args = parser.parse_args()
    print(json.dumps(configure(args.base_model, args.adapter, args.python_path, args.desktop_dir,
                               context_tokens=args.context_tokens, max_words=args.max_words,
                               native_server=args.native_server, native_model=args.native_model, group=args.model_group),
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
