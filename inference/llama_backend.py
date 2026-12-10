"""Local 16-bit llama.cpp execution; original HF/LoRA files remain untouched."""
import atexit
import ctypes
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from types import SimpleNamespace
import urllib.request

_clients = {}


def _kill_on_exit_job(process):
    """A kernel-owned job also kills the native server after an abrupt UI exit."""
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64),
                    ('flags', w.DWORD), ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t),
                    ('active', w.DWORD), ('affinity', ctypes.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ('ro', 'wo', 'oo', 'rb', 'wb', 'ob')]

    class Extended(ctypes.Structure):
        _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                    ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]

    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
    k.CreateJobObjectW.restype = w.HANDLE
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    k.CloseHandle.argtypes = [w.HANDLE]
    handle = k.CreateJobObjectW(None, None)
    limits = Extended(); limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not handle or not k.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)) or not k.AssignProcessToJobObject(handle, int(process._handle)):
        if handle:
            k.CloseHandle(handle)
        raise OSError(ctypes.get_last_error(), '无法建立本地模型进程退出保护')
    return handle, k


class NativeClient:
    def __init__(self, config):
        self.settings = config
        self.config = SimpleNamespace(max_position_embeddings=config['context_tokens'])
        self.process = None
        self.job = None
        self.keyfile = None
        self.log = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.key = secrets.token_hex(32)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
        self.url = f'http://127.0.0.1:{port}'
        from app_paths import writable_root
        logs = writable_root() / 'logs'; logs.mkdir(parents=True, exist_ok=True)
        self.keyfile = logs / f'native-{os.getpid()}.key.local'
        self.keyfile.write_text(self.key, encoding='ascii')
        self.log = (logs / 'native-model.log').open('a', encoding='utf-8')
        started = time.perf_counter()
        try:
            self.process = subprocess.Popen([
                config['native_server_path'], '-m', config['native_model_path'],
                '-c', str(config['context_tokens']), '--parallel', '1', '--device', 'Vulkan0',
                '--n-gpu-layers', '99', '--flash-attn', 'on', '-b', '512', '-ub', '256',
                '--threads', '4', '--threads-batch', '4', '--no-context-shift', '--no-webui',
                '--host', '127.0.0.1', '--port', str(port), '--api-key-file', str(self.keyfile)],
                stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            if os.name == 'nt':
                self.job = _kill_on_exit_job(self.process)
            deadline = time.monotonic() + 240
            while True:
                if self.process.poll() is not None:
                    raise ValueError('16位推理引擎启动失败，请查看 logs/native-model.log。')
                try:
                    self.request('/health', timeout=1); break
                except (OSError, ValueError):
                    if time.monotonic() > deadline:
                        raise ValueError('16位推理引擎加载超时。')
                    time.sleep(.1)
            self.startup_seconds = time.perf_counter() - started
            atexit.register(self.close)
        except BaseException:
            self.close(); raise

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait()
        if self.job:
            handle, kernel = self.job
            kernel.CloseHandle(handle); self.job = None
        if self.log:
            self.log.close(); self.log = None
        if self.keyfile:
            self.keyfile.unlink(missing_ok=True)

    def request(self, path, data=None, timeout=600):
        request = urllib.request.Request(self.url + path,
            data=json.dumps(data).encode('utf-8') if data is not None else None,
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key})
        with self.opener.open(request, timeout=timeout) as response:
            return json.load(response)

    def generate(self, prompt, task, config, json_schema=None):
        count = len(self.request('/tokenize', dict(content=prompt, add_special=False, parse_special=True))['tokens'])
        budget = config['max_new_tokens'][task]
        if count + budget > config.get('context_tokens', 32768):
            raise ValueError('输入与输出预留超出上下文，原文未截断')
        started = time.perf_counter()
        try:
            response = self.request('/completion', dict(prompt=prompt, n_predict=budget,
                temperature=0, repeat_penalty=1.05, stop=['<|im_end|>'], cache_prompt=True,
                **({'json_schema': json_schema} if json_schema is not None else {})),
                timeout=config['max_time_seconds'])
        except (OSError, ValueError):
            self.close()
            raise
        seconds = time.perf_counter() - started
        predicted = response.get('tokens_predicted', 0)
        limit = response.get('stop_type') == 'limit' or response.get('stopped_limit', False)
        return response.get('content', ''), dict(generation_seconds=seconds,
            input_tokens=count, output_tokens=predicted, hit_output_limit=bool(limit),
            stopped_early=response.get('stop_type') not in ('eos', 'word', 'limit'),
            native_timings=response.get('timings', {}), native_stop_type=response.get('stop_type'),
            inference_engine='llama_cpp_vulkan', weight_precision='BF16')


class NativeTokenizer:
    chat_template = True

    def __init__(self, config):
        self.client = get_client(config)

    def encode(self, text, **unused):
        return self.client.request('/tokenize', dict(content=text, add_special=False, parse_special=True))['tokens']

    def apply_chat_template(self, messages, **options):
        if len(messages) != 1 or messages[0]['role'] != 'user' or options.get('enable_thinking') is not False:
            raise ValueError('本地模型仅接受关闭思考的单轮任务。')
        return '<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def get_client(config):
    key = (config['native_server_path'], config['native_model_path'], config['context_tokens'])
    if key not in _clients:
        for old in _clients.values():
            old.close()
        _clients.clear()
        _clients[key] = NativeClient(config)
    return _clients[key]


def clear_clients():
    for client in _clients.values():
        client.close()
    _clients.clear()
