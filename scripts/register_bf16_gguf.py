"""Register a separately converted BF16 GGUF against its adapter export."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def file_type(path):
    """Read official GGUF v2/v3 metadata without loading tensors or dependencies."""
    with Path(path).open('rb') as stream:
        def unpack(fmt):
            size=struct.calcsize(fmt);data=stream.read(size)
            if len(data)!=size:raise ValueError('GGUF元数据不完整。')
            return struct.unpack(fmt,data)[0]
        def string():
            length=unpack('<Q')
            if length>64*1024*1024:raise ValueError('GGUF元数据字符串异常。')
            data=stream.read(length)
            if len(data)!=length:raise ValueError('GGUF元数据不完整。')
            return data.decode('utf-8')
        formats={0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
        def value(kind):
            if kind in formats:return unpack(formats[kind])
            if kind==8:return string()
            if kind==9:
                item_kind=unpack('<I');count=unpack('<Q')
                if count>10_000_000 or item_kind==9:raise ValueError('GGUF数组元数据异常。')
                if item_kind in formats:
                    stream.seek(count*struct.calcsize(formats[item_kind]),1)
                else:
                    for _ in range(count):value(item_kind)
                return None
            raise ValueError('未知GGUF元数据类型。')
        if stream.read(4)!=b'GGUF' or unpack('<I') not in (2,3):raise ValueError('不是支持的GGUF文件。')
        unpack('<Q');count=unpack('<Q')
        if count>1_000_000:raise ValueError('GGUF元数据数量异常。')
        for _ in range(count):
            key=string();kind=unpack('<I');item=value(kind)
            if key=='general.file_type':return item
    raise ValueError('GGUF未声明general.file_type。')


def register(merged_dir,gguf_path):
    merged,gguf=Path(merged_dir),Path(gguf_path)
    proof=json.loads((merged/'export-provenance.json').read_text(encoding='utf-8'))
    if (proof.get('model_group') not in ('B','C') or proof.get('precision')!='bfloat16'
            or proof.get('quantized') is not False):raise ValueError('不是已核验的独立BF16导出。')
    if file_type(gguf)!=32:raise ValueError('GGUF不是MOSTLY_BF16类型，停止注册。')
    with gguf.open('rb') as stream:proof['gguf_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
    proof.update(gguf_file_type=32,native_version='b12774')
    target=gguf.with_suffix('.provenance.json')
    target.write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
    return str(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--merged-dir',required=True)
    parser.add_argument('--gguf',required=True)
    args=parser.parse_args();print(register(args.merged_dir,args.gguf))
