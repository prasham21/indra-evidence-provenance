"""Dataset identity, atomic checkpoints, and lossless result export."""
import copy
import hashlib
import json
import os
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def identity(statement, evidence):
    return (str(statement['statement_hash']), evidence['evidence_text'],
            str(evidence.get('pmid')), evidence.get('source_api'))

def save(path, obj):
    """Atomic checkpoints, including before sending each request."""
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as handle:
        json.dump(obj, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def flatten(corpus):
    return [(si, ei) for si, s in enumerate(corpus['statements'])
            for ei in range(len(s['evidences']))]


def successful_records(attempts):
    """Expand request checkpoints without counting batch usage once per row."""
    result = {}
    for event in attempts:
        if event['status'] != 'success':
            continue
        rows = event.get('results', [event])
        indices = event.get('indices', [event['index']])
        if [row['index'] for row in rows] != indices:
            raise ValueError('Checkpoint batch mapping changed')
        for row in rows:
            if row['index'] in result:
                raise ValueError('Multiple successful classifications for one evidence')
            result[row['index']] = row
    return result


def validate_corpus(corpus):
    if not isinstance(corpus, dict) or not isinstance(corpus.get('statements'), list):
        raise ValueError('Expected an object containing a statements list')
    for statement in corpus['statements']:
        if not isinstance(statement, dict) or 'statement_hash' not in statement:
            raise ValueError('Each statement needs a statement_hash identifier')
        if not isinstance(statement.get('statement_english'), str):
            raise ValueError('Each statement needs statement_english')
        if not isinstance(statement.get('evidences'), list):
            raise ValueError('Each statement needs an evidences list')
        for evidence in statement['evidences']:
            if not isinstance(evidence, dict) or not isinstance(evidence.get('evidence_text'), str):
                raise ValueError('Each evidence needs evidence_text')
    if not flatten(corpus):
        raise ValueError('Dataset contains no evidence sentences')


def prepare(source, destination):
    """Keep every input field and evidence occurrence, in source order."""
    corpus = load(source)
    validate_corpus(corpus)
    count = len(flatten(corpus))
    files = {'input.json': corpus, 'selection.json': {'order': list(range(count))}}
    for name, value in files.items():
        path = destination / name
        if path.exists() and load(path) != value:
            raise ValueError(f'Refusing to overwrite different {path}')
    destination.mkdir(parents=True, exist_ok=True)
    for name, value in files.items():
        save(destination / name, value)
    print(f'Prepared {count} evidence sentences.')


def export(data, output, filename='classified.json'):
    """Export selected evidence, retaining metadata and explicit unresolved rows."""
    if not filename or filename in ('.', '..') or Path(filename).name != filename:
        raise ValueError('Export filename must be a filename, not a path')
    if filename in {'config.json', 'coverage.json', 'comparison.json', 'disagreements.json',
                    'classified_records.json', '.lock'}:
        raise ValueError('Export filename conflicts with a run artifact')
    corpus = load(data / 'input.json')
    config = load(output / 'config.json')
    if digest(corpus) != config['input_digest']:
        raise ValueError('Input changed')
    selected = set(config['selected_indices'])
    if len(selected) != len(config['selected_indices']) or not selected <= set(range(len(flatten(corpus)))):
        raise ValueError('Invalid selected indices')
    results = successful_records(load(p) for p in sorted((output / 'attempts').glob('*.json')))
    if results.keys() - selected:
        raise ValueError('Checkpoint contains unselected evidence')
    statements, missing, index = [], [], 0
    for statement in corpus['statements']:
        out = {k: copy.deepcopy(v) for k, v in statement.items() if k != 'evidences'}
        out['classified_evidences'] = []
        for ei, evidence in enumerate(statement['evidences']):
            if index in selected:
                row = copy.deepcopy(evidence)
                if index in results:
                    event = results[index]
                    row.update(event['classification'])
                    row.update(classification_status='success', overrides=event['overrides'])
                else:
                    row['classification_status'] = 'unresolved'
                    missing.append(index)
                row.update(sentence_index=index, evidence_index=ei)
                out['classified_evidences'].append(row)
            index += 1
        if out['classified_evidences']:
            statements.append(out)
    save(output / filename, {'statements': statements})
    coverage = {'expected': len(selected), 'successful': len(results),
                'unresolved_indices': missing, 'complete': not missing, 'result_file': filename}
    save(output / 'coverage.json', coverage)
    print(json.dumps(coverage))
    return coverage
