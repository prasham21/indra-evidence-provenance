"""Reference agreement and recorded throughput; never used during inference."""
import collections
import json
import statistics
from .policy import FIELDS
from .records import load, save, digest, flatten, identity, successful_records

def evaluate(data, output, reference_path):
    corpus = load(data / 'input.json')
    reference = load(reference_path)
    config = load(output / 'config.json')
    if digest(corpus) != config['input_digest']:
        raise ValueError('Input changed')
    if len(reference.get('statements', [])) != len(corpus['statements']):
        raise ValueError('Reference must have the same statement and evidence order as the input')
    for statement, ref in zip(corpus['statements'], reference['statements']):
        if len(statement['evidences']) != len(ref.get('classified_evidences', [])):
            raise ValueError('Reference evidence count differs from the input')
    coords = flatten(corpus)
    selected = config['selected_indices']
    attempts = [load(p) for p in sorted((output / 'attempts').glob('*.json'))]
    valid = successful_records(attempts)
    if valid.keys() - set(selected):
        raise ValueError('Checkpoint contains unselected evidence')
    pairs, records, disagreements = [], [], []
    for index in selected:
        if index not in valid:
            continue
        si, ei = coords[index]
        stmt = corpus['statements'][si]
        evidence = stmt['evidences'][ei]
        ref_stmt = reference['statements'][si]
        expected = ref_stmt['classified_evidences'][ei]
        if expected.get('classification_status', 'success') != 'success' or not expected.get('level_1'):
            raise ValueError(f'Reference classification is unresolved at {index}')
        if identity(stmt, evidence) != identity(ref_stmt, expected):
            raise ValueError(f'Reference alignment changed at {index}')
        event = valid[index]
        actual = event['classification']
        pairs.append((expected, actual))
        record = {'index': index, 'statement_index': si, 'evidence_index': ei,
                  'reference_sentence_index': expected.get('sentence_index', index),
                  'statement_hash': stmt['statement_hash'], 'statement_english': stmt['statement_english'],
                  'evidence': evidence, 'classification': dict(actual, evidence_index=ei),
                  'overrides': event['overrides']}
        records.append(record)
        fields = [f for f in FIELDS if expected.get(f) != actual.get(f)]
        if fields:
            disagreements.append(dict(record, changed_fields=fields, reference=expected))
    metrics = {}
    for field in FIELDS:
        # Include nulls: mismatched branches must count as errors, not disappear.
        confusion = collections.Counter((str(a.get(field)), str(b.get(field))) for a, b in pairs)
        labels = sorted({v for pair in confusion for v in pair})
        f1s = []
        for label in labels:
            support = sum(n for (a, b), n in confusion.items() if a == label)
            predicted = sum(n for (a, b), n in confusion.items() if b == label)
            f1s.append(2 * confusion[label, label] / (support + predicted))
        metrics[field] = {'agreement': sum(a.get(field) == b.get(field) for a, b in pairs) / len(pairs) if pairs else None,
            'macro_f1_vs_reference_including_null': statistics.mean(f1s) if f1s else None,
            'confusion': [{'reference': a, 'actual': b, 'count': n} for (a, b), n in sorted(confusion.items())]}
    sessions = [load(p) for p in (output / 'sessions').glob('*.json')]
    seconds = sum(s.get('wall_seconds', 0) for s in sessions)
    exact = sum(all(a.get(f) == b.get(f) for f in FIELDS) for a, b in pairs)
    usage = [e['response'].get('usage', {}) for e in attempts if 'response' in e]
    latencies = sorted(e['wall_seconds'] for e in attempts if 'wall_seconds' in e)
    summary = {'selected_sentences': len(selected), 'valid_sentences': len(pairs),
        'unresolved_indices': [i for i in selected if i not in valid],
        'interpretation': 'Agreement with the supplied reference; accuracy only if that reference is human-verified.',
        'exact_agreement_valid': exact / len(pairs) if pairs else None,
        'exact_agreement_all_selected': exact / len(selected) if selected else None,
        'field_metrics': metrics, 'attempts': len(attempts),
        'retries': sum(e['attempt'] > 1 for e in attempts),
        'error_counts': dict(collections.Counter(e.get('kind', e['status']) for e in attempts if e['status'] != 'success')),
        'speed': {'session_wall_seconds_including_retries': seconds,
            'timing_complete': bool(sessions) and all('wall_seconds' in s for s in sessions),
            'valid_sentences_per_minute': len(pairs) * 60 / seconds if seconds else None,
            'median_attempt_seconds': statistics.median(latencies) if latencies else None,
            'p95_attempt_seconds': latencies[min(len(latencies)-1, int(.95*len(latencies)))] if latencies else None,
            'prompt_tokens': sum(u.get('prompt_tokens', 0) for u in usage),
            'completion_tokens_including_reasoning': sum(u.get('completion_tokens', 0) for u in usage),
            'cached_tokens_reported': [u.get('prompt_tokens_details') for u in usage],
            'reference_seconds': reference.get('metadata', {}).get('elapsed_seconds'),
            'caveat': 'Reference timing may cover a different dataset or batching. Current session timing includes retries but excludes server startup and export.'}}
    save(output / 'comparison.json', summary)
    save(output / 'classified_records.json', {'records': records})
    save(output / 'disagreements.json', disagreements)
    print(json.dumps({k: v for k, v in summary.items() if k not in {'field_metrics', 'speed'}}, indent=2))
    return summary
