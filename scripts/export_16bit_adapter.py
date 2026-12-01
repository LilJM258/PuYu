"""Export a separate merged BF16 deployment copy without changing training files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def export(base, adapter, output, group):
    base, adapter, output = (Path(p).resolve() for p in (base, adapter, output))
    if output.exists():
        raise ValueError('输出目录已存在；请为独立部署副本选择新目录。')
    metadata = json.loads((adapter/'adapter_config.json').read_text(encoding='utf-8'))
    if group not in ('B', 'C') or metadata['base_model_name_or_path'] != 'Qwen/Qwen3-1.7B':
        raise ValueError('模型组别或基础模型不匹配。')
    adapter_hash = hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16,
        local_files_only=True, device_map='cpu')
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model = model.merge_and_unload(safe_merge=True)
    model.save_pretrained(output, safe_serialization=True, max_shard_size='2GB')
    AutoTokenizer.from_pretrained(str(adapter), local_files_only=True).save_pretrained(output)
    if (base/'LICENSE').is_file():
        shutil.copy2(base/'LICENSE', output/'LICENSE')
    manifest = dict(source_model='Qwen/Qwen3-1.7B', model_group=group,
        precision='bfloat16', quantized=False, adapter_sha256=adapter_hash,
        note='Separate BF16 deployment merge; original base and adapter unchanged.')
    (output/'export-provenance.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--group', required=True, choices=['B', 'C'])
    args = parser.parse_args()
    export(args.base, args.adapter, args.output, args.group)
