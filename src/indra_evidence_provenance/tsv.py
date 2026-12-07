"""Resumable, bounded preparation of INDRA processed_statements TSV exports."""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import csv
import fcntl
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from .corpus import connect, encode, file_digest, seal
from .records import save

VERSION = 'processed-statements-tsv-v1'
SCHEMA = '''
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE statements(id INTEGER PRIMARY KEY,payload TEXT NOT NULL);
CREATE TABLE papers(pmid TEXT PRIMARY KEY,title TEXT,abstract TEXT,status TEXT NOT NULL);
CREATE TABLE evidence(id INTEGER PRIMARY KEY,ordinal INTEGER UNIQUE,statement_id INTEGER NOT NULL,
 evidence_index INTEGER NOT NULL,pmid TEXT,payload TEXT NOT NULL,
 FOREIGN KEY(statement_id) REFERENCES statements(id), UNIQUE(statement_id,evidence_index));
'''


def integer_hash(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError('Hashes must be integer literals, never floats')
    number = int(value)
    if str(number) != str(value).strip() or not -(2**63) <= number < 2**63:
        raise ValueError('Invalid signed 64-bit hash')
    return number


@lru_cache(maxsize=16384)
def english(structure):
    from indra.assemblers.english import EnglishAssembler
    from indra.statements.io import stmt_from_json
    stmt = stmt_from_json(json.loads(structure))
    if stmt is None:
        raise ValueError('Unsupported INDRA statement type')
    try:
        text = EnglishAssembler([stmt]).make_model()
    except (KeyError, ValueError, TypeError, AttributeError, IndexError):
        text = None
    # Preserve a usable faithful INDRA representation for unsupported English
    # types. It is explicitly reported, not claimed to be natural-language text.
    return (text, 'english_assembler') if text else (str(stmt), 'indra_repr_fallback')


def convert_chunk(chunk):
    """Pure transformation; workers never write SQLite or fetch paper context."""
    rows, counts = [], Counter()
    csv.field_size_limit(64*1024*1024)
    for index, raw, offset in chunk:
        try:
            columns = next(csv.reader([raw.decode('utf-8')], delimiter='\t'))
            if len(columns) != 2:
                raise ValueError('Expected statement hash and JSON columns')
            sh = integer_hash(columns[0])
            obj = json.loads(columns[1])
            if not isinstance(obj, dict) or not isinstance(obj.get('evidence'), list):
                raise ValueError('Expected an INDRA statement with evidence list')
            counts['hash_disagreements'] += str(obj.get('matches_hash', sh)) != str(sh)
            original = {k: v for k, v in obj.items() if k != 'evidence'}
            structure = {k: v for k, v in original.items()
                         if k not in ('id', 'belief', 'matches_hash', 'supports', 'supported_by')}
            text, method = english(encode(structure))
            counts[method] += 1
            statement = {'statement_hash': sh, 'statement_english': text,
                         'statement_english_method': method,
                         'statement_type': obj.get('type'),
                         'source_row': index, 'indra_statement': original}
            evidence = []
            for ei, item in enumerate(obj['evidence']):
                ev = dict(item)
                sentence = ev.get('text')
                if sentence is not None and not isinstance(sentence, str):
                    raise ValueError('Evidence text is not string/null')
                ev['evidence_text'] = sentence
                if ev.get('source_hash') is not None:
                    integer_hash(ev['source_hash'])
                else:
                    # Derive with INDRA's normal algorithm; preserve original
                    # absence explicitly rather than silently invent identity.
                    from indra.statements import Evidence
                    ev['source_hash'] = Evidence._from_json(item).get_source_hash()
                    ev['source_hash_derived'] = True
                    counts['derived_source_hashes'] += 1
                direct = str(ev.get('pmid') or '').strip()
                ref = str((ev.get('text_refs') or {}).get('PMID') or '').strip()
                if direct and ref and direct != ref:
                    # Do not attach an abstract using contradictory identity.
                    pmid = None
                    ev['publication_context_status'] = 'conflicting_pmids'
                    counts['conflicting_pmids'] += 1
                else:
                    pmid = direct or ref or None
                counts['missing_pmids'] += pmid is None
                evidence.append((ei, pmid, encode(ev), bool(sentence and sentence.strip()),
                                 ev.get('paper_title'), ev.get('abstract')))
            rows.append((index, offset, encode(statement), evidence))
            counts['source_rows'] += 1
        except Exception as exc:
            raise ValueError(f'Cannot prepare source row {index}: {type(exc).__name__}: {exc}') from exc
    return rows, dict(counts)


def source_chunks(stream, start_row, batch_rows, limit_rows):
    row = start_row
    while not limit_rows or row < limit_rows:
        batch = []
        for _ in range(batch_rows):
            if limit_rows and row >= limit_rows:
                break
            line = stream.readline()
            if not line:
                break
            batch.append((row, line, stream.tell()))
            row += 1
        if not batch:
            break
        yield batch


def converted(chunks, workers):
    if workers == 1:
        for chunk in chunks:
            yield convert_chunk(chunk)
        return
    # Executor.map eagerly consumes iterators on older Python versions. Keep
    # at most 2*workers chunks queued, and preserve source order explicitly.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for chunk in chunks:
            pending.append(pool.submit(convert_chunk, chunk))
            if len(pending) >= workers*2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def prepare(source, data, shard_size=50000, *, resume=False, workers=4,
            batch_rows=5000, limit_rows=0, reserve_bytes=50*1024**3):
    source, data = Path(source).resolve(), Path(data).resolve()
    if workers < 1 or batch_rows < 1 or shard_size < 1 or limit_rows < 0:
        raise ValueError('Invalid preparation limits')
    data.mkdir(parents=True, exist_ok=True)
    with (data / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _prepare(source, data, shard_size, resume, workers, batch_rows,
                        limit_rows, reserve_bytes)


def _prepare(source, data, shard_size, resume, workers, batch_rows, limit_rows, reserve_bytes):
    import indra
    from indra.assemblers.english import assembler as english_module
    path = data / 'dataset.building.sqlite'
    if (data / 'dataset.sqlite').exists():
        raise ValueError('Dataset import already complete; enrich papers, do not overwrite')
    if path.exists() and not resume:
        raise ValueError('Preparation exists; use --resume with unchanged input')
    if not path.exists() and resume:
        raise ValueError('No checkpoint to resume; start without --resume')
    initial = source.stat()
    started = time.monotonic()
    identity = {'source_sha256': file_digest(source), 'source_format': VERSION,
                'preprocessor_sha256': file_digest(Path(__file__)),
                'english_assembler_sha256': file_digest(Path(english_module.__file__)),
                'indra_version': getattr(indra, '__version__', 'unknown'),
                'publication_keys_prepared': 'true',
                'source_row_limit': str(limit_rows), 'shard_size': str(shard_size)}
    state = {'rows': 0, 'total': 0, 'eligible': 0, 'offset': 0, 'counts': {}}
    with closing(connect(path)) as db:
        db.execute('PRAGMA cache_size=-65536')
        db.execute('PRAGMA synchronous=NORMAL')
        if not resume:
            db.executescript(SCHEMA)
            db.executemany('INSERT INTO metadata VALUES (?,?)', identity.items())
            db.execute('INSERT INTO metadata VALUES (?,?)', ('prepare_state', json.dumps(state)))
            db.commit()
        else:
            previous = dict(db.execute('SELECT key,value FROM metadata'))
            if any(previous.get(k) != value for k, value in identity.items()):
                raise ValueError('Input, conversion code, or preparation settings changed')
            state = json.loads(previous['prepare_state'])
        base_rows = state['rows']
        with gzip.open(source, 'rb') as stream:
            stream.seek(state['offset'])
            for rows, counters in converted(source_chunks(stream, state['rows'], batch_rows, limit_rows), workers):
                if shutil.disk_usage(data).free < reserve_bytes:
                    raise RuntimeError('Stopped safely before disk reserve; checkpoint can resume')
                statements, evidences, papers = [], [], {}
                for sid, offset, payload, evs in rows:
                    statements.append((sid, payload))
                    for ei, pmid, ev_payload, eligible, title, abstract in evs:
                        evidences.append((state['total'], state['eligible'] if eligible else None,
                                          sid, ei, pmid, ev_payload))
                        if pmid and (pmid not in papers or abstract):
                            papers[pmid] = (pmid, title, abstract, 'cached' if abstract else 'pending')
                        state['total'] += 1
                        state['eligible'] += int(eligible)
                    state['rows'] += 1
                    state['offset'] = offset
                state['counts'] = dict(Counter(state['counts']) + Counter(counters))
                with db:
                    db.executemany('INSERT INTO statements VALUES (?,?)', statements)
                    db.executemany('INSERT INTO evidence VALUES (?,?,?,?,?,?)', evidences)
                    db.executemany('''INSERT INTO papers VALUES (?,?,?,?) ON CONFLICT(pmid)
                        DO UPDATE SET title=excluded.title,abstract=excluded.abstract,status=excluded.status
                        WHERE papers.abstract IS NULL AND excluded.abstract IS NOT NULL''', papers.values())
                    db.execute("UPDATE metadata SET value=? WHERE key='prepare_state'", (json.dumps(state),))
                elapsed = time.monotonic()-started
                progress = {'stage': 'importing', 'committed_source_rows': state['rows'],
                            'evidence_records': state['total'], 'eligible': state['eligible'],
                            'database_bytes': path.stat().st_size,
                            'rows_per_second_this_session': round((state['rows']-base_rows)/elapsed, 1),
                            'elapsed_seconds': round(elapsed, 1)}
                save(data / 'prepare-progress.json', progress)
                print(json.dumps(progress), flush=True)
            # Reading beyond the final record verifies gzip CRC/EOF for full runs.
            full_source = not limit_rows or not stream.read(1)
        final = source.stat()
        if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise ValueError('Source changed during preparation')
        db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', {
            'statements': str(state['rows']), 'source_rows': str(state['rows']),
            'source_complete': str(full_source).lower(),
            'preparation_report': json.dumps(state['counts']),
        }.items())
        db.execute('CREATE INDEX IF NOT EXISTS evidence_statement ON evidence(statement_id,evidence_index)')
        db.commit()
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Prepared dataset integrity check failed')
    path.rename(data / 'dataset.sqlite')
    manifest = seal(data, shard_size)
    save(data / 'prepare-progress.json', {'stage': 'import_complete',
                                         'source_complete': full_source, **state,
                                         'elapsed_seconds': round(time.monotonic()-started, 1)})
    return manifest
