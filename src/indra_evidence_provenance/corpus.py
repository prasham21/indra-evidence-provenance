"""Prepare disk-backed evidence inputs; INDRA is needed only for pickle import."""
from array import array
import hashlib
import json
import os
from pathlib import Path
from contextlib import closing
import pickle
import pickletools
import sqlite3

from .records import load, save


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def encode(value):
    def numpy_value(obj):
        if type(obj).__module__.startswith('numpy') and hasattr(obj, 'tolist'):
            return obj.tolist()
        raise TypeError(f'Cannot serialize {type(obj).__name__}')
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=numpy_value)


def read_pickle(path, consume):
    """Two passes release pickle memo entries at last use, and stream root items.

    Never import arbitrary pickle globals. The supported INDRA classes and NumPy
    scalars are explicitly resolved. No source objects are altered by this reader.
    """
    import indra.statements as statements
    import numpy
    counts = array('I')
    with path.open('rb') as handle:
        for op, arg, _ in pickletools.genops(handle):
            if op.name == 'MEMOIZE':
                counts.append(0)
            elif op.name in ('BINGET', 'LONG_BINGET'):
                counts[arg] += 1
            elif op.name in ('PUT', 'BINPUT', 'LONG_BINPUT', 'GET', 'EXT1', 'EXT2', 'EXT4', 'PERSID', 'BINPERSID'):
                raise ValueError('Only protocol-4/5 INDRA list pickles are supported')
    print(f'Importing pickle; indexed {len(counts):,} memo entries.', flush=True)

    class Memo(dict):
        position = 0
        def __len__(self):
            return self.position
        def __setitem__(self, key, value):
            self.position += 1
            if counts[key]:
                super().__setitem__(key, value)
        def __getitem__(self, key):
            value = super().__getitem__(key)
            counts[key] -= 1
            if not counts[key]:
                super().__delitem__(key)
            return value

    class Root:
        count = 0
        def append(self, statement):
            if not isinstance(statement, statements.Statement):
                raise ValueError('Expected a list of INDRA Statements')
            consume(statement, self.count)
            self.count += 1
        def extend(self, values):
            for value in values:
                self.append(value)

    class Reader(pickle._Unpickler):
        dispatch = pickle._Unpickler.dispatch.copy()
        def find_class(self, module, name):
            if module.startswith('indra.statements.'):
                cls = getattr(statements, name, None)
                if isinstance(cls, type) and cls.__module__ == module:
                    return cls
            if module == 'numpy' and name == 'dtype':
                return numpy.dtype
            if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == 'scalar':
                return numpy.core.multiarray.scalar
            raise ValueError(f'Unsupported pickle global: {module}.{name}')
        def empty_list(self):
            self.append(Root() if len(self.memo) == 0 else [])
        dispatch[pickle.EMPTY_LIST[0]] = empty_list

    with path.open('rb') as handle:
        reader = Reader(handle)
        reader.memo = Memo()
        root = reader.load()
        if not isinstance(root, Root) or handle.read(1):
            raise ValueError('Expected exactly one pickled list')
    return root.count


def connect(path, readonly=False):
    if readonly:
        return sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    db = sqlite3.connect(path)
    db.execute('PRAGMA foreign_keys=ON')
    return db


def seal(data, shard_size=50000):
    path = data / 'dataset.sqlite'
    with closing(connect(path, True)) as db:
        count = db.execute('SELECT count(*) FROM evidence WHERE ordinal IS NOT NULL').fetchone()[0]
        total = db.execute('SELECT count(*) FROM evidence').fetchone()[0]
        meta = dict(db.execute('SELECT key,value FROM metadata'))
        context = dict(db.execute('SELECT status,count(*) FROM papers GROUP BY status'))
        with_title, with_abstract = db.execute('''SELECT
            coalesce(sum(coalesce(p.title,'') != ''),0),
            coalesce(sum(coalesce(p.abstract,'') != ''),0)
            FROM evidence e JOIN papers p USING(pmid) WHERE e.ordinal IS NOT NULL''').fetchone()
    manifest = {'format': 'evidence-sqlite-v1', 'sha256': file_digest(path),
                'source_sha256': meta['source_sha256'], 'statements': int(meta['statements']),
                'eligible': count, 'total_evidence': total, 'excluded_without_text': total-count,
                'paper_status': context, 'records_with_abstract': with_abstract,
                'records_with_title': with_title,
                'shard_size': shard_size, 'shards': (count+shard_size-1)//shard_size}
    for key in ('source_format', 'source_rows', 'source_row_limit', 'source_complete',
                'indra_version', 'english_assembler_sha256', 'preprocessor_sha256'):
        if key in meta:
            manifest[key] = meta[key]
    if 'preparation_report' in meta:
        manifest['preparation_report'] = json.loads(meta['preparation_report'])
    save(data / 'dataset.json', manifest)
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest


def prepare(source, data, shard_size=50000, *, resume=False, workers=4,
            batch_rows=5000, limit_rows=0):
    if str(source).endswith('.tsv.gz'):
        from .tsv import prepare as prepare_tsv
        return prepare_tsv(source, data, shard_size, resume=resume, workers=workers,
                           batch_rows=batch_rows, limit_rows=limit_rows)
    if resume or limit_rows:
        raise ValueError('Preparation resume/row limit currently require .tsv.gz input')
    if shard_size < 1:
        raise ValueError('shard-size must be positive')
    data.mkdir(parents=True, exist_ok=True)
    if (data / 'dataset.sqlite').exists() or (data / 'dataset.building.sqlite').exists():
        raise ValueError('Dataset already exists; use a new directory')
    path = data / 'dataset.building.sqlite'
    db = connect(path)
    db.executescript('''
        CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
        CREATE TABLE statements(id INTEGER PRIMARY KEY,payload TEXT NOT NULL);
        CREATE TABLE papers(pmid TEXT PRIMARY KEY,title TEXT,abstract TEXT,status TEXT NOT NULL);
        CREATE TABLE evidence(id INTEGER PRIMARY KEY,ordinal INTEGER UNIQUE,statement_id INTEGER NOT NULL,
          evidence_index INTEGER NOT NULL,pmid TEXT,payload TEXT NOT NULL,
          FOREIGN KEY(statement_id) REFERENCES statements(id), UNIQUE(statement_id,evidence_index));
    ''')
    ordinal = total = statement_count = 0
    source_sha = file_digest(source)
    def add(statement, sid):
        nonlocal ordinal, total, statement_count
        if not isinstance(statement.get('statement_english'), str):
            raise ValueError('Missing statement_english')
        evidences = statement['evidences']
        db.execute('INSERT INTO statements VALUES (?,?)', (sid, encode({k:v for k,v in statement.items() if k != 'evidences'})))
        for ei, evidence in enumerate(evidences):
            ev = dict(evidence)
            text = ev.get('evidence_text')
            if text is not None and not isinstance(text, str):
                raise ValueError('Evidence text must be a string or null')
            eligible = bool(text and text.strip())
            identifier = ev.get('pmid') or (ev.get('text_refs') or {}).get('PMID')
            pmid = str(identifier) if identifier else None
            # Paper context is stored once; retain any record-specific context in the payload.
            if pmid:
                db.execute('INSERT OR IGNORE INTO papers VALUES (?,?,?,?)',
                           (pmid, ev.get('paper_title'), ev.get('abstract'), 'cached' if ev.get('abstract') else 'pending'))
            db.execute('INSERT INTO evidence VALUES (?,?,?,?,?,?)',
                       (total, ordinal if eligible else None, sid, ei, pmid, encode(ev)))
            total += 1
            ordinal += int(eligible)
        statement_count += 1
        if statement_count % 1000 == 0:
            db.commit()
            if statement_count % 10000 == 0:
                print(f'Prepared {statement_count:,} statements; {ordinal:,} text records.', flush=True)
    try:
        if source.suffix == '.pkl':
            def add_indra(statement, sid):
                obj = statement.to_json()
                evidences = obj.pop('evidence', [])
                add({'statement_hash': obj['matches_hash'], 'statement_english': str(statement),
                     'statement_type': type(statement).__name__, 'indra_statement': obj,
                     'evidences': [dict(ev, evidence_text=ev.get('text')) for ev in evidences]}, sid)
            read_pickle(source, add_indra)
        elif source.suffix == '.jsonl':
            with source.open() as handle:
                for sid, line in enumerate(handle):
                    add(json.loads(line), sid)
        else:
            try:
                import ijson
            except ImportError as exc:
                raise ValueError('Install ijson to stream a JSON corpus, or provide JSONL') from exc
            with source.open('rb') as handle:
                for sid, statement in enumerate(ijson.items(handle, 'statements.item', use_float=True)):
                    add(statement, sid)
        db.executemany('INSERT INTO metadata VALUES (?,?)', [('source_sha256', source_sha), ('statements', str(statement_count)), ('shard_size', str(shard_size))])
        db.execute('CREATE INDEX evidence_statement ON evidence(statement_id,evidence_index)')
        db.commit()
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Dataset integrity check failed')
    finally:
        db.close()
    path.rename(data / 'dataset.sqlite')
    return seal(data, shard_size)


def fetch_pubmed(pmids):
    """Fetch one <=200-PMID batch through INDRA; preserve failures for retry."""
    from indra.literature import pubmed_client
    from xml.etree.ElementTree import ParseError
    try:
        metadata = pubmed_client.get_metadata_for_ids(
            pmids, get_abstracts=True, prepend_title=False)
    except ParseError as exc:
        raise ValueError('Invalid PubMed XML response') from exc
    if metadata is None:
        raise OSError('INDRA PubMed metadata request failed')
    return {pmid: (record.get('title'), record.get('abstract') or None)
            for pmid, record in metadata.items()}


def papers(data, seed=None, fetch=False):
    import fcntl
    with (data / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _papers(data, seed, fetch)


def _papers(data, seed=None, fetch=False):
    """Resumable context enrichment. Do this before any classification jobs."""
    import time
    db = connect(data / 'dataset.sqlite')
    manifest = load(data / 'dataset.json') if (data / 'dataset.json').exists() else {
        'shard_size': int(dict(db.execute('SELECT key,value FROM metadata')).get('shard_size', 50000))}
    db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('shard_size', str(manifest['shard_size'])))
    db.commit()
    # Invalidate the seal before mutation; failed/partial preparation cannot run.
    (data / 'dataset.json').unlink(missing_ok=True)
    try:
        prepared_keys = db.execute("SELECT value FROM metadata WHERE key='publication_keys_prepared'").fetchone()
        if prepared_keys != ('true',):
            # Older datasets need this repair; TSV import already normalizes
            # keys and explicitly excludes contradictory PMIDs from context.
            db.execute("UPDATE evidence SET pmid=CAST(json_extract(payload,'$.text_refs.PMID') AS TEXT) "
                       "WHERE pmid IS NULL AND coalesce(CAST(json_extract(payload,'$.text_refs.PMID') AS TEXT),'') != ''")
            db.execute("UPDATE evidence SET pmid=NULL WHERE pmid=''")
            db.execute("DELETE FROM papers WHERE pmid=''")
            db.execute("INSERT OR IGNORE INTO papers SELECT DISTINCT pmid,NULL,NULL,'pending' FROM evidence WHERE pmid IS NOT NULL")
        db.execute("UPDATE papers SET status='invalid_id' WHERE (pmid GLOB '*[^0-9]*' OR pmid='0') AND status IN ('pending','fetch_error','not_found')")
        db.commit()
        if seed and str(seed).endswith(('.sqlite', '.sqlite3')):
            seed = Path(seed).resolve()
            if seed == (data/'dataset.sqlite').resolve():
                raise ValueError('Paper seed must be a different database')
            db.execute('ATTACH DATABASE ? AS paper_seed', (seed.as_uri()+'?mode=ro',))
            db.execute('''UPDATE papers SET
                title=(SELECT title FROM paper_seed.papers s WHERE s.pmid=papers.pmid),
                abstract=(SELECT abstract FROM paper_seed.papers s WHERE s.pmid=papers.pmid),
                status='cached'
                WHERE status='pending' AND EXISTS
                (SELECT 1 FROM paper_seed.papers s WHERE s.pmid=papers.pmid
                 AND coalesce(s.abstract,'') != '' AND s.status IN ('cached','available'))''')
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)',
                       ('paper_seed', str(seed)))
            db.commit()
            db.execute('DETACH DATABASE paper_seed')
            print('Reused paper context from SQLite seed.', flush=True)
        elif seed:
            import ijson
            with seed.open('rb') as handle:
                for statement in ijson.items(handle, 'statements.item', use_float=True):
                    for ev in statement.get('evidences', []):
                        if ev.get('pmid') and ev.get('abstract'):
                            db.execute("UPDATE papers SET title=?,abstract=?,status='cached' WHERE pmid=? AND status='pending'",
                                       (ev.get('paper_title'), ev['abstract'], str(ev['pmid'])))
            db.commit()
            print('Reused available paper context from seed.', flush=True)
        if fetch:
            from concurrent.futures import ThreadPoolExecutor
            import threading
            remaining = db.execute("SELECT count(*) FROM papers WHERE status IN ('pending','fetch_error')").fetchone()[0]
            rate_lock = threading.Lock()
            last_request = [0.0]
            abort = threading.Event()
            def batch(pmids):
                for attempt in range(3):
                    if abort.is_set():
                        return pmids, None
                    if attempt:
                        time.sleep(2 ** attempt)
                    with rate_lock:
                        time.sleep(max(0, .4 - (time.monotonic() - last_request[0])))
                        last_request[0] = time.monotonic()
                    try:
                        return pmids, fetch_pubmed(pmids)
                    except (OSError, ValueError) as exc:
                        print(f'PubMed batch retry {attempt+1}: {type(exc).__name__}', flush=True)
                abort.set()
                return pmids, None
            fetched = 0
            def pending_batches():
                last = ''
                while True:
                    ids = [r[0] for r in db.execute(
                        "SELECT pmid FROM papers WHERE status IN ('pending','fetch_error') AND pmid>? ORDER BY pmid LIMIT 200", (last,))]
                    if not ids:
                        return
                    last = ids[-1]
                    yield ids
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    for pending in pending_batches():
                        pmids, result = pool.submit(batch, pending).result()
                        for pmid in pmids:
                            title, abstract = result.get(pmid, (None, None)) if result is not None else (None, None)
                            status = ('fetch_error' if result is None else 'not_found' if pmid not in result
                                      else 'available' if abstract else 'no_abstract')
                            db.execute('UPDATE papers SET title=?,abstract=?,status=? WHERE pmid=?', (title, abstract, status, pmid))
                        db.commit()
                        fetched += len(pmids)
                        print(f'Checked {fetched:,}/{remaining:,} remaining PMIDs', flush=True)
                        if result is None:
                            raise RuntimeError('PubMed fetch failed three times; repeat papers --fetch to resume.')
                finally:
                    abort.set()
            db.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', ('papers_source', 'INDRA pubmed_client / NCBI PubMed EFetch'))
            db.commit()
    finally:
        db.close()
        seal(data, manifest['shard_size'])
