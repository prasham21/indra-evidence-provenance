"""Bounded retries, concurrent requests, and guarded resume."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
import fcntl
import hashlib
import signal
import threading
from pathlib import Path
import time
import urllib.error
import uuid
from .client import api, payload_for, parse, schema, INSTRUCTION, server_version
from .records import load, save, digest, flatten, validate_corpus

MAX_ATTEMPTS = 3
MAX_GENERATIONS = 2
TRANSIENT_CODES = {408, 429, 500, 502, 503, 504}

class ContextBudgetError(ValueError):
    pass

def process(index, statement, config, output, store=None, stopping=None):
    # Avoid scanning all 61k checkpoints for every sentence.
    paths = [output / 'attempts' / f'{index:06d}.{n:02d}.json'
             for n in range(1, MAX_ATTEMPTS + 1)]
    paths = [p for p in paths if p.exists()]
    history = store.history(index) if store else [load(p) for p in paths]
    if any(e['status'] == 'success' for e in history):
        return True, False
    if any(e.get('fatal') for e in history):
        return False, True
    # A started checkpoint without a terminal state consumed an attempt; a retry
    # may repeat remote work, since a broken connection cannot prove cancellation.
    generations = sum(e.get('response') is not None or e['status'] == 'started' for e in history)
    feedback = next((e.get('error') for e in reversed(history) if e.get('kind') == 'validation'), None)
    for number in range(len(history) + 1, MAX_ATTEMPTS + 1):
        if stopping is not None and stopping.is_set():
            return False, False
        if generations >= MAX_GENERATIONS:
            break
        if history:
            time.sleep(min(8, 2 ** (number - 1)))
        payload = payload_for(statement, config, feedback, generations)
        event = {'index': index, 'attempt': number, 'status': 'started',
                 'started_at': time.time(), 'payload': payload}
        if 'indices' in statement:
            event['indices'] = statement['indices']
        path = output / 'attempts' / f'{index:06d}.{number:02d}.json'
        store.save(event) if store else save(path, event)
        start = time.monotonic()
        fatal = False
        try:
            if 'indices' in statement and config.get('context_preflight'):
                root = config['base_url'].rstrip('/').removesuffix('/v1')
                tokens = api(root, '/tokenize', {
                    'model': config['model'], 'messages': payload['messages'],
                    'add_generation_prompt': True,
                    'chat_template_kwargs': payload.get('chat_template_kwargs',
                        ({'reasoning_effort': config['reasoning_effort']} if config.get('reasoning_effort') else {})),
                }, config['timeout'], api_key_env=config.get('api_key_env'))
                event['prompt_token_count'] = tokens['count']
                event['server_max_model_len'] = tokens['max_model_len']
                if tokens['count'] + config['max_tokens'] > tokens['max_model_len']:
                    raise ContextBudgetError('Batch input plus reserved output exceeds server context; no input was truncated')
            response = api(config['base_url'], '/chat/completions', payload, config['timeout'], api_key_env=config.get('api_key_env'))
            event['response'] = response
            generations += 1
            raw, rows, overrides = parse(response, statement)
            event.update(status='success', raw=raw)
            if 'indices' in statement:
                event['results'] = [dict(index=i, classification=row, overrides=changes)
                                    for i, row, changes in zip(statement['indices'], rows, overrides)]
            else:
                event.update(classification=rows[0], overrides=overrides[0])
        except ContextBudgetError as exc:
            fatal = True
            event.update(status='failed', kind='context', error=str(exc), fatal=True)
        except urllib.error.HTTPError as exc:
            fatal = exc.code not in TRANSIENT_CODES
            event.update(status='failed', kind='http', http_status=exc.code,
                         error=exc.read().decode(errors='replace')[:4000], fatal=fatal)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            feedback = str(exc)
            event.update(status='failed', kind='validation', error=feedback)
        except OSError as exc:
            event.update(status='failed', kind='transport', error=str(exc))
        event.update(finished_at=time.time(), wall_seconds=time.monotonic() - start)
        store.save(event) if store else save(path, event)
        history.append(event)
        print(f'evidence={index} count={len(statement["evidences"])} attempt={number} status={event["status"]} '
              f'seconds={event["wall_seconds"]:.2f} {event.get("error", "")[:200]}', flush=True)
        if event['status'] == 'success':
            return True, False
        if fatal:
            return False, True
    return False, False


def metric_snapshot(base, output, name, api_key_env=None):
    # Preserve raw counters; do not mistake aggregate server metrics for measured
    # request throughput, or missing cached_tokens for zero cache hits.
    root = base.rstrip('/').removesuffix('/v1')
    try:
        (output / name).write_text(api(root, '/metrics', timeout=10, text=True, api_key_env=api_key_env))
    except (OSError, ValueError) as exc:
        (output / name).write_text('Metrics unavailable: ' + str(exc))


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    # Prevent two clients concurrently modifying the same output directory.
    with (output / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(args)


def run_locked(args):
    with ExitStack() as resources:
        return _run_locked(args, resources)


def _run_locked(args, resources):
    output = args.output
    prompt_file = getattr(args, 'prompt_file', None)
    if prompt_file is not None:
        system_prompt = prompt_file.read_text(encoding='utf-8')
        if not system_prompt.strip():
            raise ValueError('Prompt file is empty')
    (output / 'attempts').mkdir(exist_ok=True)
    (output / 'sessions').mkdir(exist_ok=True)
    dataset = None
    if (args.data / 'dataset.json').exists():
        from .storage import Dataset
        dataset = Dataset(args.data)
        resources.callback(dataset.close)
        size = getattr(args, 'shard_size', None)
        size = dataset.manifest['shard_size'] if size is None else size
        start = getattr(args, 'shard_index', 0) * size
        end = min(start + size, dataset.manifest['eligible'])
        if size < 1 or start < 0 or start >= end:
            raise ValueError('Invalid or empty shard')
        selected = range(start, min(end, start + args.limit) if args.limit else end)
        input_digest = dataset.manifest['sha256']
    else:
        if getattr(args, 'shard_index', 0) or getattr(args, 'shard_size', None):
            raise ValueError('Sharding requires a SQLite dataset')
        corpus = load(args.data / 'input.json')
        validate_corpus(corpus)
        coords = flatten(corpus)
        selection = args.data / 'selection.json'
        order = load(selection)['order'] if selection.exists() else list(range(len(coords)))
        if sorted(order) != list(range(len(coords))):
            raise ValueError('Selection must contain each evidence index exactly once')
        selected = order[:args.limit] if args.limit else order
        input_digest = digest(corpus)
    batch_size = getattr(args, 'batch_size', 1)
    models = api(args.base_url, '/models', api_key_env=args.api_key_env)
    if args.model not in [m['id'] for m in models['data']]:
        raise ValueError('Requested model is not served at this endpoint')
    config = {'model': args.model, 'model_revision_declared': args.model_revision,
              'base_url': args.base_url, 'max_tokens': args.max_tokens,
              'reasoning_effort': args.reasoning_effort,
              'chat_template_kwargs': args.chat_template_kwargs,
              'api_key_env': args.api_key_env,
              'context_preflight': args.context_preflight,
              'workers': args.workers, 'timeout': args.timeout,
              'input_digest': input_digest, 'schema_digest': digest(schema()),
              'instruction': INSTRUCTION, 'max_attempts': MAX_ATTEMPTS,
              'max_generations': MAX_GENERATIONS, 'prefix_caching_declared': args.prefix_caching,
              'source_hashes': {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(Path(__file__).parent.rglob('*')) if p.suffix in ('.py', '.txt')}}
    if prompt_file is not None:
        config['system_prompt'] = system_prompt
    if dataset:
        if batch_size != 1:
            raise ValueError('SQLite runs currently require one evidence per request')
        config.update(storage='sqlite', selected_range=[selected.start, selected.stop])
    else:
        config['selected_indices'] = selected
    if batch_size > 1:
        config.update(batch_size=batch_size, prompt_mode='cross_statement_v7_batch25',
                      schema_digest=digest(schema(batch_size)),
                      instruction='Per-batch exact count and indices; rationale maximum 240 characters per row.')
    manifest = output / 'config.json'
    if manifest.exists() and load(manifest) != config:
        raise ValueError('Run configuration changed; use a new output directory')
    save(manifest, config)
    session = {'started_at': time.time(), 'status': 'running', 'selected': len(selected), 'server_version': server_version(args.base_url, args.api_key_env)}
    sid = uuid.uuid4().hex
    session_path = output / 'sessions' / (sid + '.json')
    save(session_path, session)
    metric_snapshot(args.base_url, output, sid + '.metrics-before.txt', args.api_key_env)
    store = None
    if dataset:
        from .storage import Checkpoints
        store = Checkpoints(output, getattr(args, 'work_dir', None), config)
        resources.callback(store.close)
        completed = store.completed()
        rows = (row for row in dataset.rows(selected.start, selected.stop) if row[0] not in completed)
    else:
        batches = (selected[i:i + batch_size] for i in range(0, len(selected), batch_size))
        pending_indices = iter(batches)
    stopping = threading.Event()
    def request_stop(*_):
        stopping.set()
        if store:
            store.backup(force=True)
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            resources.callback(signal.signal, sig, signal.signal(sig, request_stop))
    stop = False
    consecutive_failures = 0
    failed_items = 0
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {}
            def submit():
                if stopping.is_set():
                    return
                if dataset:
                    row = next(rows, None)
                    if row is not None:
                        index, request, _, _ = row
                        pending[pool.submit(process, index, request, config, output, store, stopping)] = [index]
                    return
                indices = next(pending_indices, None)
                if indices is None:
                    return
                items = []
                for index in indices:
                    si, ei = coords[index]
                    original = corpus['statements'][si]
                    items.append({'statement_english': original['statement_english'],
                                  'evidence': original['evidences'][ei]})
                if batch_size == 1:
                    request = dict(original, evidences=[items[0]['evidence']])
                else:
                    request = {'indices': indices, 'batch_items': items,
                               'evidences': [item['evidence'] for item in items]}
                pending[pool.submit(process, indices[0], request, config, output)] = indices
            for _ in range(args.workers):
                submit()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    indices = pending.pop(future)
                    success, fatal = future.result()
                    failed_items += len(indices) if not success else 0
                    consecutive_failures = 0 if success else consecutive_failures + 1
                    stop = stop or fatal or consecutive_failures >= 3
                if not stop:
                    for _ in done:
                        submit()
        session['status'] = 'interrupted' if stopping.is_set() else ('stopped_after_failures' if stop else ('finished_with_failures' if failed_items else 'finished'))
    finally:
        session.update(finished_at=time.time(), wall_seconds=time.time() - session['started_at'])
        if session['status'] == 'running':
            session['status'] = 'interrupted'
        save(session_path, session)
        if store:
            store.backup(force=True)
            from .storage import status
            status(output, save_report=True)
        metric_snapshot(args.base_url, output, sid + '.metrics-after.txt', args.api_key_env)
    print('Run finished; checkpoints saved.', flush=True)
    return 143 if stopping.is_set() else (2 if stop or failed_items else 0)
