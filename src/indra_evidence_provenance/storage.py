"""Read-only datasets and one transactional checkpoint database per job."""
from functools import lru_cache
import json
import os
from pathlib import Path
from contextlib import closing
import sqlite3
import threading
import time
import zlib

from .corpus import connect, file_digest
from .records import load, save, digest


def pack(value):
    return zlib.compress(json.dumps(value, separators=(',', ':')).encode(), 1)


def unpack(value):
    return json.loads(zlib.decompress(value))


class Dataset:
    def __init__(self, data):
        self.manifest = load(data / 'dataset.json')
        if self.manifest['format'] != 'evidence-sqlite-v1':
            raise ValueError('Unsupported dataset format')
        if file_digest(data / 'dataset.sqlite') != self.manifest['sha256']:
            raise ValueError('Dataset changed; prepare/seal a new dataset before running')
        if any(self.manifest.get('paper_status', {}).get(k, 0) for k in ('pending', 'fetch_error')):
            raise ValueError('Finish paper context preparation before inference/export')
        self.db = connect(data / 'dataset.sqlite', True)

    @lru_cache(maxsize=64)
    def statement(self, sid):
        return json.loads(self.db.execute('SELECT payload FROM statements WHERE id=?', (sid,)).fetchone()[0])

    def rows(self, start, stop):
        query = '''SELECT e.ordinal,e.statement_id,e.evidence_index,e.payload,p.title,p.abstract,e.id,e.pmid
                   FROM evidence e LEFT JOIN papers p USING(pmid)
                   WHERE ordinal>=? AND ordinal<? ORDER BY ordinal'''
        for index, sid, ei, payload, title, abstract, original_id, pmid in self.db.execute(query, (start, stop)):
            ev = json.loads(payload)
            if not ev.get('pmid') and pmid:
                ev['original_pmid'] = ev.get('pmid')
                ev['pmid'] = pmid
            if not ev.get('paper_title'):
                ev['paper_title'] = title
            if not ev.get('abstract'):
                ev['abstract'] = abstract
            yield index, dict(self.statement(sid), evidences=[ev]), ei, original_id

    def close(self):
        self.statement.cache_clear()
        self.db.close()


class Checkpoints:
    """Workers serialize writes; HPC jobs use local storage and atomic snapshots.

    A hard node loss may replay work since the last snapshot. Completed snapshots
    are internally consistent; each evidence has at most one exported result.
    """
    def __init__(self, output, work_dir=None, config=None):
        self.output = output
        self.saved = output / 'results.sqlite'
        self.lock = threading.RLock()
        self.last_backup = time.monotonic()
        self.path = self.saved
        if work_dir is not None:
            work_dir.mkdir(parents=True, exist_ok=True)
            self.path = work_dir / 'results.sqlite'
            if self.path.exists():
                raise ValueError('Work directory must be fresh; resume from persistent snapshots')
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        if self.path != self.saved and self.saved.exists():
            with closing(connect(self.saved, True)) as src:
                src.backup(self.db)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS attempts(idx INTEGER,attempt INTEGER,status TEXT,event BLOB NOT NULL,
              PRIMARY KEY(idx,attempt));
            CREATE TABLE IF NOT EXISTS results(idx INTEGER PRIMARY KEY,event BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        ''')
        if config is not None:
            identity = digest(config)
            previous = self.db.execute("SELECT value FROM metadata WHERE key='run_digest'").fetchone()
            if previous and previous[0] != identity:
                self.db.close()
                raise ValueError('Checkpoint database belongs to another run')
            self.db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', ('run_digest', identity))
        self.db.commit()
        self.dirty = True

    def history(self, index):
        with self.lock:
            return [unpack(r[0]) for r in self.db.execute(
                'SELECT event FROM attempts WHERE idx=? ORDER BY attempt', (index,))]

    def save(self, event):
        with self.lock, self.db:
            self.db.execute('INSERT OR REPLACE INTO attempts VALUES (?,?,?,?)',
                            (event['index'], event['attempt'], event['status'], pack(event)))
            if event['status'] == 'success':
                for row in event.get('results', [event]):
                    result = {k: row[k] for k in ('index', 'classification', 'overrides')}
                    self.db.execute('INSERT INTO results VALUES (?,?)', (row['index'], pack(result)))
            self.dirty = True
        self.backup()

    def completed(self):
        with self.lock:
            return {r[0] for r in self.db.execute('SELECT idx FROM results')}

    def backup(self, force=False):
        with self.lock:
            if self.path == self.saved or not self.dirty or (not force and time.monotonic()-self.last_backup < 30):
                return
            temp = self.saved.with_suffix('.snapshot.tmp')
            with closing(sqlite3.connect(temp)) as target:
                self.db.backup(target)
            with temp.open('rb') as handle:
                os.fsync(handle.fileno())
            os.replace(temp, self.saved)
            directory = os.open(self.output, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self.last_backup = time.monotonic()
            self.dirty = False

    def close(self):
        try:
            self.backup(force=True)
        finally:
            self.db.close()


def export(data, output, filename='classified.json'):
    dataset = Dataset(data)
    config = load(output / 'config.json')
    if config['input_digest'] != dataset.manifest['sha256']:
        dataset.close()
        raise ValueError('Dataset does not match run')
    start, stop = config['selected_range']
    if Path(filename).name != filename or filename in ('config.json', 'coverage.json', 'dataset.json') or not filename.endswith('.json'):
        dataset.close()
        raise ValueError('Use a distinct JSON filename')
    db = connect(output / 'results.sqlite', True)
    temp = output / (filename + '.tmp')
    success = missing = 0
    current_sid = None
    try:
        if db.execute('SELECT count(*) FROM results WHERE idx<? OR idx>=?', (start, stop)).fetchone()[0]:
            raise ValueError('Result outside selected range')
        with temp.open('w') as handle, (output / 'unresolved.jsonl.tmp').open('w') as failures:
            handle.write('{"statements":[')
            first_statement = first_evidence = True
            for index, statement, ei, original_id in dataset.rows(start, stop):
                # Original statement ordinals are represented by UUID/hash plus evidence position;
                # the source row lookup keeps identical statements distinct.
                sid = dataset.db.execute('SELECT statement_id FROM evidence WHERE id=?', (original_id,)).fetchone()[0]
                if sid != current_sid:
                    if not first_statement:
                        handle.write(']}')
                    if not first_statement:
                        handle.write(',')
                    meta = {k:v for k,v in statement.items() if k != 'evidences'}
                    handle.write(json.dumps(meta, ensure_ascii=False)[:-1] + ',"classified_evidences":[')
                    first_statement = False
                    first_evidence = True
                    current_sid = sid
                ev = statement['evidences'][0]
                row = db.execute('SELECT event FROM results WHERE idx=?', (index,)).fetchone()
                if row:
                    result = unpack(row[0])
                    ev.update(result['classification'], overrides=result['overrides'], classification_status='success')
                    success += 1
                else:
                    ev['classification_status'] = 'unresolved'
                    failures.write(json.dumps({'sentence_index': index}) + '\n')
                    missing += 1
                ev.update(sentence_index=index, evidence_index=ei, original_evidence_id=original_id)
                if not first_evidence:
                    handle.write(',')
                handle.write(json.dumps(ev, ensure_ascii=False))
                first_evidence = False
            if not first_statement:
                handle.write(']}')
            handle.write(']}\n')
        os.replace(temp, output / filename)
        os.replace(output / 'unresolved.jsonl.tmp', output / 'unresolved.jsonl')
        coverage = {'expected': stop-start, 'successful': success, 'unresolved': missing,
                    'complete': success == stop-start, 'result_file': filename}
        save(output / 'coverage.json', coverage)
        print(json.dumps(coverage))
        return coverage
    finally:
        db.close()
        dataset.close()


def merge(data, outputs, destination):
    """Merge disjoint, complete shard databases, never silently deduplicate."""
    if destination.exists():
        raise ValueError('Merge destination must be new')
    manifest = load(data / 'dataset.json')
    if file_digest(data / 'dataset.sqlite') != manifest['sha256']:
        raise ValueError('Dataset changed')
    configurations = [load(p / 'config.json') for p in outputs]
    comparable = lambda c: {k:v for k,v in c.items() if k not in ('selected_range', 'base_url')}
    if not configurations or any(comparable(c) != comparable(configurations[0]) for c in configurations):
        raise ValueError('Shard configurations differ')
    ordered = sorted(zip(outputs, configurations), key=lambda item: item[1]['selected_range'][0])
    next_index = 0
    for path, cfg in ordered:
        start, stop = cfg['selected_range']
        if start != next_index or stop <= start or cfg['input_digest'] != manifest['sha256']:
            raise ValueError('Shards overlap, are missing, or use a different dataset')
        next_index = stop
    if next_index != manifest['eligible']:
        raise ValueError('Shards do not cover the full dataset')
    temporary = destination.with_name(destination.name + '.building')
    temporary.mkdir(parents=True, exist_ok=False)
    target = sqlite3.connect(temporary / 'results.sqlite')
    target.execute('CREATE TABLE results(idx INTEGER PRIMARY KEY,event BLOB NOT NULL)')
    try:
        for path, cfg in ordered:
            start, stop = cfg['selected_range']
            with closing(connect(path / 'results.sqlite', True)) as src:
                identity = src.execute("SELECT value FROM metadata WHERE key='run_digest'").fetchone()
                if not identity or identity[0] != digest(cfg):
                    raise ValueError(f'Checkpoint/configuration mismatch: {path}')
                count, low, high = src.execute('SELECT count(*),min(idx),max(idx) FROM results').fetchone()
                if (count, low, high) != (stop-start, start, stop-1):
                    raise ValueError(f'Incomplete or invalid shard: {path}')
                target.executemany('INSERT INTO results VALUES (?,?)', src.execute('SELECT idx,event FROM results'))
            target.commit()
        cfg = dict(configurations[0], selected_range=[0, next_index])
        save(temporary / 'config.json', cfg)
        save(temporary / 'coverage.json', {'expected': next_index, 'successful': next_index, 'complete': True})
    finally:
        target.close()
    temporary.rename(destination)


def status(output, save_report=False):
    """Compact progress and timing; never infer finished work from the last index."""
    config = load(output / 'config.json')
    start, stop = config['selected_range']
    with closing(connect(output / 'results.sqlite', True)) as db:
        success = db.execute('SELECT count(*) FROM results').fetchone()[0]
        attempts = db.execute('SELECT count(*) FROM attempts').fetchone()[0] if db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='attempts'").fetchone() else None
    sessions = [load(p) for p in (output / 'sessions').glob('*.json')]
    timing_complete = bool(sessions) and all('wall_seconds' in s for s in sessions)
    seconds = sum(s.get('wall_seconds', 0) for s in sessions)
    report = {'expected': stop-start, 'successful': success, 'unresolved': stop-start-success,
              'complete': success == stop-start, 'attempts': attempts,
              'session_seconds': seconds if timing_complete else None,
              'sentences_per_minute': success*60/seconds if timing_complete and seconds else None,
              'timing_complete': timing_complete}
    if save_report:
        save(output / 'coverage.json', report)
    print(json.dumps(report))
    return report
