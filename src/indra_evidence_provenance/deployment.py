"""Serve a cached model, or serve and classify within one Slurm allocation."""
import argparse
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import tempfile
from urllib.parse import urlsplit

from .cli import profile
from .client import api


def container(image, gpu=False):
    if not image or not Path(image).is_file():
        raise ValueError('Set LLM_IMAGE to an existing vLLM Apptainer .sif file')
    caches = {}
    for name in ('HF_HOME', 'VLLM_CACHE_ROOT'):
        if not os.environ.get(name):
            raise ValueError(f'Set {name} to a cache directory')
        caches[name] = Path(os.environ[name]).expanduser().resolve()
    scratch_root = os.environ.get('LLM_SCRATCH') or f'/scratch/{Path.home().name}'
    scratch = Path(scratch_root).expanduser().resolve() / (
        'evidence-' + os.environ.get('SLURM_JOB_ID', 'setup')
    )
    home = scratch / 'apptainer_home'
    paths = {'XDG_CACHE_HOME': home / '.cache', 'TRITON_CACHE_DIR': scratch / 'cache/triton',
             'FLASHINFER_WORKSPACE_BASE': scratch / 'cache/flashinfer'}
    for path in (home, *paths.values(), *caches.values()):
        path.mkdir(parents=True, exist_ok=True)
    env = {'PYTHONNOUSERSITE': '1', **{k: str(v) for k, v in (paths | caches).items()},
           'NO_PROXY': 'localhost,127.0.0.1', 'no_proxy': 'localhost,127.0.0.1',
           'GLOO_SOCKET_IFNAME': 'lo', 'NCCL_SOCKET_IFNAME': 'lo',
           'NCCL_NET_PLUGIN': 'none', 'NCCL_NET': 'Socket'}
    for name in ('CUDA_VISIBLE_DEVICES', 'HF_TOKEN',
                 'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY'):
        if name in os.environ:
            env[name] = os.environ[name]
    # APPTAINERENV avoids placing authentication secrets in process arguments.
    for name, value in env.items():
        os.environ['APPTAINERENV_' + name] = value
    binds = os.environ.get('LLM_BIND_PATHS')
    if not binds:
        binds = ','.join(str(path) for path in dict.fromkeys((scratch, *caches.values())))
    return ['apptainer', 'exec', *(['--nv'] if gpu else []), '--cleanenv',
            '--home', str(home), '-B', binds, str(image)]


def server_command(config, revision, workers):
    server = config.get('server', {})
    allowed = {'tensor_parallel_size', 'max_model_len', 'gpu_memory_utilization',
               'extra_args', 'env', 'cuda_compat_path'}
    if not isinstance(server, dict) or server.keys() - allowed:
        raise ValueError('Unknown server profile keys')
    if not isinstance(config.get('model'), str) or not config['model']:
        raise ValueError('Profile requires a model')
    if not re.fullmatch('[0-9a-f]{40}', revision or ''):
        raise ValueError('Use a pinned model commit via profile or --revision-file')
    count = server.get('tensor_parallel_size', 1)
    if type(count) is not int or count < 1 or type(workers) is not int or workers < 1:
        raise ValueError('GPU count and workers must be positive integers')
    context = server.get('max_model_len', 16384)
    memory = server.get('gpu_memory_utilization', .85)
    if type(context) is not int or context < 1 or type(memory) not in (float, int) or not 0 < memory < 1:
        raise ValueError('Invalid server context length or GPU memory fraction')
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('Start serving inside a Slurm GPU allocation')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if not all(visible) or len(visible) != count:
        raise ValueError(f'Profile requires {count} visible GPUs on one node')
    url = urlsplit(config.get('base_url', 'http://127.0.0.1:18000/v1'))
    if url.hostname not in ('localhost', '127.0.0.1') or url.scheme != 'http' or url.path != '/v1':
        raise ValueError('Local serving requires http://127.0.0.1:PORT/v1')
    prefix = config.get('prefix_caching', 'off')
    if prefix not in ('on', 'off'):
        raise ValueError('Serving requires explicit prefix_caching on or off')
    extra = server.get('extra_args', [])
    if not isinstance(extra, list) or any(not isinstance(x, str) for x in extra):
        raise ValueError('server.extra_args must be a list of strings')
    controlled = ('--model', '--revision', '--host', '--port', '--tensor-parallel-size',
                  '--max-num-seqs', '--enable-prefix-caching', '--no-enable-prefix-caching')
    if any(x.split('=')[0] in controlled for x in extra):
        raise ValueError('server.extra_args overrides a controlled setting')
    command = ['vllm', 'serve', config['model'], '--revision', revision,
        '--host', '127.0.0.1', '--port', str(url.port or 80),
        '--tensor-parallel-size', str(count), '--max-num-seqs', str(workers),
        '--max-model-len', str(context),
        '--gpu-memory-utilization', str(memory),
        '--enable-prefix-caching' if prefix == 'on' else '--no-enable-prefix-caching', *extra]
    if not isinstance(server.get('env', {}), dict):
        raise ValueError('server.env must be an object')
    for name, value in server.get('env', {}).items():
        if not re.fullmatch('[A-Z][A-Z0-9_]*', name) or not isinstance(value, str):
            raise ValueError('server.env must contain uppercase environment names and string values')
        os.environ['APPTAINERENV_' + name] = value
    os.environ['APPTAINERENV_HF_HUB_OFFLINE'] = '1'
    compat = server.get('cuda_compat_path')
    if compat:
        if not isinstance(compat, str) or not compat.startswith('/'):
            raise ValueError('cuda_compat_path must be an absolute container path')
        # An explicit deployment workaround, never a global CUDA override.
        command = ['bash', '-c', 'export LD_LIBRARY_PATH="$1:${LD_LIBRARY_PATH:-}"; shift; exec "$@"',
                   'compat', compat, *command]
    return command


def stop(process):
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def job(args, command, config, revision, workers):
    """Own both process groups; save checkpoints and stop children on job termination."""
    if args.data is None or args.output is None:
        raise ValueError('job requires --data and --output')
    args.output.mkdir(parents=True, exist_ok=True)
    base = config.get('base_url', 'http://127.0.0.1:18000/v1')
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(('127.0.0.1', urlsplit(base).port or 80))
    server = client = None
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupted)
    common = ['--data', str(args.data), '--output', str(args.output)]
    classify = [sys.executable, '-m', 'indra_evidence_provenance']
    extra = ['--base-url', base, '--limit', str(getattr(args, 'limit', 0))]
    prompt_file = getattr(args, 'prompt_file', None)
    if prompt_file is not None:
        extra += ['--prompt-file', str(prompt_file)]
    work = None
    if (args.data / 'dataset.json').exists():
        # Mutable SQLite lives on node-local storage, not a shared NFS/Lustre path.
        work = tempfile.TemporaryDirectory(prefix='evidence-', dir='/tmp')
        extra += ['--work-dir', work.name, '--shard-index', str(args.shard_index)]
        if args.shard_size:
            extra += ['--shard-size', str(args.shard_size)]
    try:
        with (args.output / 'server.log').open('a') as log:
            server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 900
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Server exited; inspect server.log')
                try:
                    api(base.removesuffix('/v1'), '/health', timeout=5, text=True)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Server readiness timeout; inspect server.log')
                    time.sleep(5)
            client = subprocess.Popen([*classify, 'run', '--config', str(args.config),
                *common, '--model-revision', revision, '--workers', str(workers),
                '--batch-size', str(args.batch_size), *extra], start_new_session=True)
            status = client.wait()
            client = None
            if not (args.data / 'dataset.json').exists() and (args.output / 'config.json').exists():
                subprocess.run([*classify, 'export', *common], check=True)
            return status
    finally:
        stop(client)
        stop(server)
        if work:
            work.cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['cache', 'serve', 'job'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--port', type=int, help='Override the local vLLM server port')
    parser.add_argument('--image', default=os.environ.get('LLM_IMAGE'))
    parser.add_argument('--revision-file', type=Path, help='cache writes the pinned commit; serve/job reads it')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--shard-index', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    parser.add_argument('--shard-offset', type=int, default=0, help='Add to the array task index for subsequent arrays')
    parser.add_argument('--shard-size', type=int)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.batch_size < 1:
            raise ValueError('batch-size must be positive')
        if args.shard_offset < 0:
            raise ValueError('shard-offset must be nonnegative')
        args.shard_index += args.shard_offset
        config = profile(args.config)
        port = args.port
        if args.action == 'job' and args.data and (args.data / 'dataset.json').exists():
            from .records import load
            manifest = load(args.data / 'dataset.json')
            if any(manifest['paper_status'].get(k, 0) for k in ('pending', 'fetch_error')):
                raise ValueError('Finish PubMed context preparation before submitting inference')
            if args.output is None or args.shard_index < 0:
                raise ValueError('Specify output and a nonnegative shard index')
            size = manifest['shard_size'] if args.shard_size is None else args.shard_size
            if size < 1 or args.shard_index * size >= manifest['eligible']:
                raise ValueError('Shard is outside this dataset')
            args.output = args.output / f'shard-{args.shard_index:05d}'
            # Concurrent tasks on the same host must bind different API ports.
            if port is None:
                port = 18000 + args.shard_index
        if port is not None:
            if not 1 <= port <= 65535:
                raise ValueError('Local API port must be between 1 and 65535')
            config['base_url'] = f'http://127.0.0.1:{port}/v1'
        revision = config.get('model_revision')
        if args.revision_file and args.revision_file.exists():
            revision = args.revision_file.read_text().strip()
        if args.action == 'cache':
            if args.revision_file is None:
                raise ValueError('cache requires --revision-file')
            args.revision_file.parent.mkdir(parents=True, exist_ok=True)
            script = ('from huggingface_hub import HfApi, snapshot_download; import sys; '
                      'm,r=sys.argv[1:]; r=r or HfApi().model_info(m).sha; '
                      'snapshot_download(m, revision=r); print(r)')
            result = subprocess.check_output([*container(args.image), 'python3', '-c', script,
                                              config['model'], revision or ''], text=True)
            revision = result.strip().splitlines()[-1]
            if not re.fullmatch('[0-9a-f]{40}', revision):
                raise ValueError('Download did not return a pinned commit')
            args.revision_file.write_text(revision + '\n')
            print('Cached revision:', revision)
            return 0
        workers = args.workers if args.workers is not None else config.get('workers', 8)
        prefix = container(args.image, gpu=True)
        serve = server_command(config, revision, workers)
        command = [*prefix, *serve]
        print(shlex.join(serve), flush=True)
        if args.action == 'serve':
            os.execvp(command[0], command)
        return job(args, command, config, revision, workers)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
