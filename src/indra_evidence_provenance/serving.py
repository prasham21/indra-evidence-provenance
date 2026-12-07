"""Build a read-only serving artifact from saved classification checkpoints."""
import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from .corpus import connect, file_digest
from .policy import LEVEL_1_VALUES
from .records import digest, load
from .storage import unpack
from .tsv import integer_hash


def publication_key(evidence, stored_pmid):
    refs = evidence.get('text_refs') or {}
    pmid = str(evidence.get('pmid') or stored_pmid or '').strip()
    ref_pmid = str(refs.get('PMID') or '').strip()
    if pmid and ref_pmid and pmid != ref_pmid:
        return None
    if pmid or ref_pmid:
        value = pmid or ref_pmid
        return f'PMID:{value}' if value.isdigit() else None
    pmcid = str(refs.get('PMCID') or '').strip().upper()
    if pmcid:
        return f'PMCID:{pmcid}' if re.fullmatch(r'PMC\d+', pmcid) else None
    doi = str(refs.get('DOI') or '').strip().lower().removeprefix('https://doi.org/')
    return f'DOI:{doi}' if re.fullmatch(r'10\.\d+/\S+', doi) else None


def checkpoint_rows(dataset, run, manifest):
    config = load(run / 'config.json')
    start, end = config['selected_range']
    if config['input_digest'] != manifest['sha256'] or not (
        0 <= start < end <= manifest['eligible']
    ):
        raise ValueError(f'{run}: checkpoint does not identify the selected dataset')
    checkpoint = run / 'results.sqlite'
    with closing(connect(checkpoint, readonly=True)) as source:
        if source.execute("SELECT 1 FROM sqlite_schema WHERE name='metadata'").fetchone():
            run_digest = source.execute(
                "SELECT value FROM metadata WHERE key='run_digest'"
            ).fetchone()
            if run_digest != (digest(config),):
                raise ValueError(f'{run}: config does not match the checkpoint')
        else:
            coverage = load(run / 'coverage.json')
            stats = source.execute('SELECT count(*), min(idx), max(idx) FROM results').fetchone()
            if (start != 0 or end != manifest['eligible'] or not coverage.get('complete')
                    or stats != (end, 0, end - 1)):
                raise ValueError(f'{run}: merged checkpoint is incomplete')
        source.execute('ATTACH DATABASE ? AS corpus',
                       (dataset.as_uri() + '?mode=ro&immutable=1',))
        for index, event, statement, evidence, pmid in source.execute('''
            SELECT r.idx, r.event, s.payload, e.payload, e.pmid
            FROM results r
            LEFT JOIN corpus.evidence e ON e.ordinal = r.idx
            LEFT JOIN corpus.statements s ON s.id = e.statement_id
            ORDER BY r.idx
        '''):
            event = unpack(event)
            if not start <= index < end or event['index'] != index or statement is None:
                raise ValueError(f'{run}: result {index} does not identify input evidence')
            yield json.loads(statement), json.loads(evidence), pmid, event


def build(sources, output, run_id, taxonomy_version='v7'):
    """Keep the first annotation per identity and retain distinct alternatives."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(input_rows=0, serving_rows=0, invalid_hashes=0,
                     missing_publication=0, duplicates=0, conflict_alternatives=0)
    manifests = {}
    with TemporaryDirectory(dir=output.parent) as temporary:
        artifact = Path(temporary) / output.name
        with closing(sqlite3.connect(artifact)) as db, db:
            db.executescript('''
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE evidence_provenance (
                    statement_hash INTEGER NOT NULL, source_hash INTEGER NOT NULL,
                    publication_key TEXT NOT NULL, annotation TEXT NOT NULL,
                    PRIMARY KEY (statement_hash, source_hash, publication_key)
                ) WITHOUT ROWID;
                CREATE TABLE conflicts (
                    statement_hash INTEGER NOT NULL, source_hash INTEGER NOT NULL,
                    publication_key TEXT NOT NULL, annotation TEXT NOT NULL,
                    PRIMARY KEY (statement_hash, source_hash, publication_key, annotation)
                ) WITHOUT ROWID;
            ''')
            for data, run in sources:
                dataset = (Path(data) / 'dataset.sqlite').resolve()
                if dataset not in manifests:
                    manifest = load(dataset.parent / 'dataset.json')
                    if (manifest['format'] != 'evidence-sqlite-v1' or
                            manifest['sha256'] != file_digest(dataset)):
                        raise ValueError(f'{data}: dataset does not match its manifest')
                    manifests[dataset] = manifest
                for stmt, evidence, pmid, event in checkpoint_rows(dataset, Path(run), manifests[dataset]):
                    counts['input_rows'] += 1
                    try:
                        hashes = (integer_hash(stmt.get('statement_hash')),
                                  integer_hash(evidence.get('source_hash')))
                    except ValueError:
                        counts['invalid_hashes'] += 1
                        continue
                    publication = publication_key(evidence, pmid)
                    if not publication:
                        counts['missing_publication'] += 1
                        continue
                    annotation = dict(event['classification'],
                                      overrides=event.get('overrides', []),
                                      _publication_key=publication)
                    if annotation.get('level_1') not in LEVEL_1_VALUES:
                        raise ValueError('Invalid provenance label in checkpoint')
                    annotation.pop('evidence_index', None)
                    key = (*hashes, publication)
                    payload = json.dumps(annotation, sort_keys=True, allow_nan=False)
                    result = db.execute(
                        'INSERT OR IGNORE INTO evidence_provenance VALUES (?,?,?,?)',
                        (*key, payload),
                    )
                    if result.rowcount:
                        counts['serving_rows'] += 1
                        continue
                    existing, = db.execute('''
                        SELECT annotation FROM evidence_provenance
                        WHERE statement_hash=? AND source_hash=? AND publication_key=?
                    ''', key).fetchone()
                    if existing == payload:
                        counts['duplicates'] += 1
                    else:
                        result = db.execute('INSERT OR IGNORE INTO conflicts VALUES (?,?,?,?)',
                                            (*key, payload))
                        counts['conflict_alternatives'] += result.rowcount
            if not counts['serving_rows']:
                raise ValueError('No successful classifications with usable identities')
            metadata = {
                'schema_version': '3', 'run_id': run_id, 'taxonomy_version': taxonomy_version,
                'validation_status': 'runtime_matching',
                'matching_policy': 'current-response-statement-source-publication-v1',
                'import_report': json.dumps(counts, sort_keys=True),
            }
            db.executemany('INSERT INTO metadata VALUES (?,?)', metadata.items())
            if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise ValueError('Serving database integrity check failed')
        os.link(artifact, output)
    return dict(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', action='append', nargs=2, required=True,
                        metavar=('DATASET_DIR', 'RUN_DIR'),
                        help='Repeat in priority order for multiple runs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--taxonomy-version', default='v7')
    args = parser.parse_args(argv)
    try:
        report = build(args.source, args.output, args.run_id, args.taxonomy_version)
    except (ValueError, OSError, KeyError, sqlite3.Error) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
