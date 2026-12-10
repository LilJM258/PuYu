"""Owned, authenticated Windows named-pipe worker. No network listener."""
import ctypes
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener

_previous_config = None


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def _execute(request_path, result_path, count):
    global _previous_config
    import gc
    from inference import model_pipeline
    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    config = request['config']
    torch = None
    if config.get('inference_engine') != 'llama_cpp':
        import torch
        torch.set_num_threads(4)
    key = json.dumps(config, sort_keys=True)
    if _previous_config is not None and _previous_config != key:
        from inference.llama_backend import clear_clients
        clear_clients()
        model_pipeline._model.cache_clear()
        model_pipeline._tokenizer.cache_clear()
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
    _previous_config = key
    config_path = Path(request_path).with_name('config.json')
    _atomic_json(config_path, config)
    os.environ['PUYU_MODEL_CONFIG'] = str(config_path)
    awake = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001))
    try:
        report = model_pipeline.generate_review(request['essay'], request['tasks'],
                    include_annotations=request.get('include_annotations', False))
        report['model_info'].update(torch_version=torch.__version__ if torch else None,
          cuda_version=torch.version.cuda if torch else None,
          gpu_name=torch.cuda.get_device_name() if torch and torch.cuda.is_available() else None,
          prevent_idle_sleep_requested=awake, persistent_worker=True,worker_pid=os.getpid(),worker_request_number=count)
        _atomic_json(result_path, report)
        if config.get('inference_engine') == 'llama_cpp' and report.get('task_errors'):
            from inference.llama_backend import clear_clients
            clear_clients()
            model_pipeline._model.cache_clear()
            model_pipeline._tokenizer.cache_clear()
    finally:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if awake:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def _watch_client(pid, finished):
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE,wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        os._exit(4)
    try:
        while not finished.is_set():
            if kernel.WaitForSingleObject(handle, 250) == 0 and not finished.is_set():
                os._exit(4)
    finally:
        kernel.CloseHandle(handle)


def serve(state_path):
    """The entry point installs a watch on the owning UI service before here."""
    state_path = Path(state_path)
    state = json.loads(state_path.read_text(encoding='utf-8'))
    count = 0
    try:
        with Listener(state['address'], family='AF_PIPE', authkey=bytes.fromhex(state['authkey'])) as listener:
            while True:
                with listener.accept() as connection:
                    command = json.loads(connection.recv_bytes(16384))
                    finished = threading.Event()
                    threading.Thread(target=_watch_client,args=(command['client_pid'],finished),daemon=True).start()
                    try:
                        count += 1
                        _execute(command['request'], command['result'], count)
                        finished.set()
                        connection.send_bytes(b'{"ok":true}')
                    except Exception as exc:
                        finished.set()
                        connection.send_bytes(json.dumps({'ok':False,'error':str(exc)}).encode('utf-8'))
    finally:
        try:
            latest = json.loads(state_path.read_text(encoding='utf-8'))
            if latest.get('address') == state['address']:
                state_path.unlink()
        except (OSError,ValueError):
            pass


def run_persistent(request_path, result_path, parent_pid):
    """A lightweight client started by the existing file-protocol caller."""
    request_path, result_path = Path(request_path), Path(result_path)
    logs = request_path.parent.parent
    state_path = logs / f'model-server-{parent_pid}.local.json'
    reused = True

    def connect():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        return Client(state['address'], family='AF_PIPE', authkey=bytes.fromhex(state['authkey']))

    try:
        connection = connect()
    except (OSError, ValueError, EOFError):
        reused = False
        state = dict(address=rf'\\.\pipe\PuYu-{parent_pid}-{secrets.token_hex(8)}',authkey=secrets.token_hex(32))
        _atomic_json(state_path,state)
        script = Path(__file__).resolve().parents[1]/'scripts/model_worker.py'
        with (logs/'model-server.log').open('a',encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable,'-X','utf8','-u',str(script),
                '--parent-pid',str(parent_pid),'--server-state',str(state_path)],
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 60
        while True:
            try:
                connection = connect()
                break
            except (OSError,ValueError,EOFError):
                if process.poll() is not None or time.monotonic()>deadline:
                    if process.poll() is None:
                        process.terminate()
                    raise ValueError('本地常驻模型进程启动失败，请查看model-server.log。')
                time.sleep(.1)
    request = json.loads(request_path.read_text(encoding='utf-8'))
    timeout = 180 + (request['config'].get('max_review_seconds') or request['config']['max_time_seconds']*len(request['tasks']))
    with connection:
        connection.send_bytes(json.dumps(dict(request=str(request_path),result=str(result_path),client_pid=os.getpid())).encode('utf-8'))
        if not connection.poll(timeout):
            raise ValueError('常驻模型处理超时；客户端退出后将终止本次模型进程。')
        reply = json.loads(connection.recv_bytes(16384))
    if not reply['ok']:
        raise ValueError(reply.get('error','模型进程处理失败。'))
    report = json.loads(result_path.read_text(encoding='utf-8'))
    report['model_info']['worker_reused'] = reused
    _atomic_json(result_path,report)
