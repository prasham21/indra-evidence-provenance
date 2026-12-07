"""One interface for preparation, classification, evaluation, and export."""
import argparse
import sqlite3
from pathlib import Path
from urllib.parse import urlsplit

from . import records

DEFAULTS = dict(base_url='http://127.0.0.1:18000/v1', model_revision=None,
                workers=8, batch_size=1, max_tokens=4096, reasoning_effort=None,
                chat_template_kwargs={}, timeout=600, prefix_caching='unknown',
                api_key_env=None, context_preflight=False)


def profile(path):
    value = records.load(path) if path else {}
    allowed = {'model', *DEFAULTS, 'server'}
    if not isinstance(value, dict) or value.keys() - allowed:
        raise ValueError(f'Unknown profile keys; allowed: {sorted(allowed)}')
    return value


def resolve_run(args):
    values = {**DEFAULTS, **{k: v for k, v in profile(args.config).items() if k != 'server'}}
    for key in {'model', *DEFAULTS}:
        if getattr(args, key, None) is not None:
            values[key] = getattr(args, key)
    for key in ('workers', 'batch_size', 'max_tokens', 'timeout'):
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if args.limit < 0:
        raise ValueError('limit cannot be negative')
    if not isinstance(values.get('model'), str) or not values['model']:
        raise ValueError('Specify --model or a model profile')
    if values['reasoning_effort'] not in (None, 'low', 'medium', 'high'):
        raise ValueError('reasoning_effort must be low, medium, high, or null')
    if not isinstance(values['chat_template_kwargs'], dict):
        raise ValueError('chat_template_kwargs must be an object')
    if values['chat_template_kwargs'] and values['reasoning_effort'] is not None:
        raise ValueError('Use reasoning_effort or chat_template_kwargs, not both')
    for key in ('api_key_env', 'model_revision'):
        if values[key] is not None and not isinstance(values[key], str):
            raise ValueError(f'{key} must be a string or null')
    if type(values['context_preflight']) is not bool:
        raise ValueError('context_preflight must be a boolean')
    if values['prefix_caching'] not in ('on', 'off', 'unknown'):
        raise ValueError('prefix_caching must be on, off, or unknown')
    if not isinstance(values['base_url'], str):
        raise ValueError('base_url must be a URL string')
    url = urlsplit(values['base_url'])
    if url.scheme not in ('http', 'https') or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('base_url must be HTTP(S), without credentials, query, or fragment')
    for key, value in values.items():
        setattr(args, key, value)
    return args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    prepare = commands.add_parser('prepare', help='Prepare JSON or SQLite inputs, preserving metadata and source order')
    prepare.add_argument('--input', type=Path, required=True)
    prepare.add_argument('--data', type=Path, required=True)
    prepare.add_argument('--storage', choices=['json', 'sqlite'], default='json')
    prepare.add_argument('--shard-size', type=int, default=50000)
    prepare.add_argument('--resume', action='store_true', help='Resume a checkpointed TSV import')
    prepare.add_argument('--workers', type=int, default=4, help='CPU preparation workers for TSV input')
    prepare.add_argument('--batch-rows', type=int, default=5000, help='Bounded TSV conversion/checkpoint batch')
    prepare.add_argument('--limit-rows', type=int, default=0, help='TSV pilot row limit; 0 prepares the entire source')
    papers = commands.add_parser('papers', help='Cache PubMed context and reseal a dataset before running')
    papers.add_argument('--data', type=Path, required=True)
    papers.add_argument('--seed', type=Path)
    papers.add_argument('--fetch', action='store_true')
    merge = commands.add_parser('merge', help='Verify complete disjoint shards and combine results')
    merge.add_argument('--data', type=Path, required=True)
    merge.add_argument('--output', type=Path, required=True)
    merge.add_argument('--shards', type=Path, nargs='+', required=True)
    status = commands.add_parser('status', help='Count saved SQLite results and report recorded timing')
    status.add_argument('--output', type=Path, required=True)
    run = commands.add_parser('run', help='Classify or resume unchanged checkpoints')
    run.add_argument('--config', type=Path)
    run.add_argument('--prompt-file', type=Path, help='Use a different system prompt for this run')
    run.add_argument('--data', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--shard-index', type=int, default=0)
    run.add_argument('--shard-size', type=int)
    run.add_argument('--work-dir', type=Path, help='Node-local SQLite working directory; snapshots remain in output')
    run.add_argument('--limit', type=int, default=0, help='Sentence count; 0 selects all')
    for name in ('model', 'base-url', 'model-revision', 'api-key-env'):
        run.add_argument('--' + name)
    for name in ('workers', 'batch-size', 'max-tokens', 'timeout'):
        run.add_argument('--' + name, type=int)
    run.add_argument('--reasoning-effort', choices=['low', 'medium', 'high'])
    run.add_argument('--prefix-caching', choices=['on', 'off', 'unknown'])
    run.add_argument('--context-preflight', action=argparse.BooleanOptionalAction, default=None,
                     help='Check batch context with vLLM /tokenize; otherwise disabled')
    evaluate = commands.add_parser('evaluate', help='Compare saved labels against an aligned reference')
    evaluate.add_argument('--reference', type=Path, required=True)
    export = commands.add_parser('export', help='Assemble metadata and classifications into JSON')
    export.add_argument('--filename', default='classified.json')
    for command in (evaluate, export):
        command.add_argument('--data', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == 'prepare':
            if args.storage == 'sqlite':
                from .corpus import prepare as prepare_sqlite
                prepare_sqlite(args.input, args.data, args.shard_size,
                               resume=args.resume, workers=args.workers,
                               batch_rows=args.batch_rows, limit_rows=args.limit_rows)
            else:
                records.prepare(args.input, args.data)
        elif args.action == 'papers':
            from .corpus import papers as enrich
            enrich(args.data, args.seed, args.fetch)
        elif args.action == 'status':
            from .storage import status as report
            report(args.output)
        elif args.action == 'merge':
            from .storage import merge as merge_shards
            merge_shards(args.data, args.shards, args.output)
        elif args.action == 'run':
            from .runner import run as classify
            return classify(resolve_run(args))
        elif args.action == 'evaluate':
            if (args.data / 'dataset.json').exists():
                raise ValueError('Reference evaluation currently requires the original JSON input format')
            from .evaluation import evaluate as compare
            compare(args.data, args.output, args.reference)
        else:
            if (args.data / 'dataset.json').exists():
                from .storage import export
                export(args.data, args.output, args.filename)
            else:
                records.export(args.data, args.output, args.filename)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(2, f'{exc}\n')
    return 0
