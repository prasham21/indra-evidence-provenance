"""TSV conversion identity, restart safety and shared-paper context."""
from contextlib import closing
import csv
import gzip
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from indra_evidence_provenance import corpus, storage, tsv


@unittest.skipUnless(importlib.util.find_spec('indra'), 'Preparation requires INDRA')
class TsvTests(unittest.TestCase):
    def source(self, root):
        from indra.statements import Agent, Activation, Evidence
        a, b = Agent('A'), Agent('B')
        stmts = [Activation(a, b, evidence=[Evidence(text=text, pmid='123', source_api='reach')])
                 for text in ['A activates B.', 'A activates B.', None]]
        # Keep original PMID absence and nested annotations in the second record.
        objs = [s.to_json() for s in stmts]
        del objs[1]['evidence'][0]['pmid']
        objs[1]['evidence'][0]['text_refs'] = {'PMID': '123'}
        objs[1]['evidence'][0]['annotations'] = {'keep': ['x', 7]}
        path = root/'input.tsv.gz'
        with gzip.open(path, 'wt', newline='') as handle:
            writer = csv.writer(handle, delimiter='\t')
            writer.writerows((obj['matches_hash'], json.dumps(obj)) for obj in objs)
        return path, objs

    def test_lossless_instances_english_and_sqlite_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, original = self.source(root)
            data = root/'data'
            tsv.prepare(source, data, workers=1, batch_rows=2, reserve_bytes=0)
            self.assertEqual(json.loads((data/'dataset.json').read_text())['eligible'], 2)
            with closing(corpus.connect(data/'dataset.sqlite', True)) as db:
                saved = [json.loads(r[0]) for r in db.execute('SELECT payload FROM evidence ORDER BY id')]
                self.assertNotIn('pmid', saved[1])
                self.assertEqual(saved[1]['annotations'], {'keep': ['x', 7]})
                self.assertEqual([r[0] for r in db.execute('SELECT pmid FROM evidence')], ['123']*3)
                s = json.loads(db.execute('SELECT payload FROM statements LIMIT 1').fetchone()[0])
                self.assertEqual(s['statement_english'], 'A activates B.')
                self.assertEqual(s['indra_statement']['id'], original[0]['id'])
                self.assertEqual(db.execute('SELECT count(*) FROM statements').fetchone()[0], 3)
            seed = root/'paper-cache.sqlite'
            with closing(sqlite3.connect(seed)) as db:
                db.execute('CREATE TABLE papers(pmid TEXT PRIMARY KEY,title TEXT,abstract TEXT,status TEXT)')
                db.execute("INSERT INTO papers VALUES ('123','Title','Full abstract','available')")
                db.commit()
            corpus.papers(data, seed=seed)
            ds = storage.Dataset(data)
            rows = list(ds.rows(0, 2))
            self.assertEqual([r[3] for r in rows], [0, 1])
            self.assertEqual(rows[1][1]['evidences'][0]['abstract'], 'Full abstract')
            self.assertEqual(rows[1][1]['evidences'][0]['paper_title'], 'Title')
            self.assertEqual(ds.manifest['records_with_title'], 2)
            self.assertEqual(ds.manifest['records_with_abstract'], 2)
            self.assertEqual(ds.manifest['source_complete'], 'true')
            ds.close()

    def test_checkpoint_resume_preserves_ordinals_and_rejects_changed_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.source(root)
            data = root/'data'
            original = tsv.convert_chunk
            calls = 0
            def interrupted(chunk):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError('Simulated interruption')
                return original(chunk)
            with patch.object(tsv, 'convert_chunk', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    tsv.prepare(source, data, workers=1, batch_rows=1, reserve_bytes=0)
            with closing(corpus.connect(data/'dataset.building.sqlite', True)) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM evidence').fetchone()[0], 1)
            with self.assertRaisesRegex(ValueError, 'settings changed'):
                tsv.prepare(source, data, resume=True, workers=1, limit_rows=2, reserve_bytes=0)
            tsv.prepare(source, data, resume=True, workers=1, batch_rows=2, reserve_bytes=0)
            with closing(corpus.connect(data/'dataset.sqlite', True)) as db:
                self.assertEqual(db.execute('SELECT id,ordinal FROM evidence ORDER BY id').fetchall(),
                                 [(0, 0), (1, 1), (2, None)])

    def test_conflicting_publication_does_not_attach_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, objs = self.source(root)
            objs[0]['evidence'][0]['text_refs'] = {'PMID': '999'}
            with gzip.open(source, 'wt', newline='') as handle:
                csv.writer(handle, delimiter='\t').writerow((objs[0]['matches_hash'], json.dumps(objs[0])))
            data = root/'data'
            tsv.prepare(source, data, workers=1, reserve_bytes=0)
            corpus.papers(data)
            ds = storage.Dataset(data)
            ev = next(ds.rows(0, 1))[1]['evidences'][0]
            self.assertIsNone(ev['abstract'])
            self.assertEqual(ev['pmid'], '123')
            self.assertEqual(ev['text_refs'], {'PMID': '999'})
            self.assertEqual(ev['publication_context_status'], 'conflicting_pmids')
            ds.close()

    def test_bounded_workers_preserve_source_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self.source(root)
            tsv.prepare(source, root/'data', workers=2, batch_rows=1, reserve_bytes=0)
            with closing(corpus.connect(root/'data/dataset.sqlite', True)) as db:
                self.assertEqual([r[0] for r in db.execute('SELECT id FROM statements ORDER BY id')], [0, 1, 2])
