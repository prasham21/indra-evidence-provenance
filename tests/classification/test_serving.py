from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from indra_evidence_provenance import cli, corpus, records, runner, serving
from indra_evidence_provenance.storage import Checkpoints
from test_runner import response, statement


class ServingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.data = self.root / 'data'
        self.output = self.root / 'serving.sqlite'
        fixture = statement()
        first = dict(fixture['evidences'][0], source_hash='9007199254740993')
        fixture['evidences'] = [first, dict(first, pmid='12346'), first]
        source = self.root / 'input.jsonl'
        source.write_text(json.dumps(fixture) + '\n')
        self.manifest = corpus.prepare(source, self.data)

    def test_workflow_checkpoints_build_a_serving_database(self):
        run = self.root / 'run'

        def api(base, route, *args, **kwargs):
            if route == '/models':
                return {'data': [{'id': 'fixture'}]}
            if route == '/chat/completions':
                return response()
            return ''

        with patch.object(runner, 'api', side_effect=api):
            self.assertEqual(cli.main(['run', '--model', 'fixture',
                                       '--data', str(self.data), '--output', str(run)]), 0)
        report = serving.build([(self.data, run)], self.output, 'test')
        self.assertEqual(report['serving_rows'], 2)
        self.assertEqual(report['duplicates'], 1)
        with closing(corpus.connect(self.output, readonly=True)) as db:
            self.assertEqual(db.execute(
                'SELECT source_hash, publication_key FROM evidence_provenance'
            ).fetchall(), [(9007199254740993, 'PMID:12345'),
                           (9007199254740993, 'PMID:12346')])
            metadata = dict(db.execute('SELECT key,value FROM metadata'))
            self.assertEqual(metadata['schema_version'], '3')
            self.assertEqual(metadata['validation_status'], 'runtime_matching')
            self.assertEqual(metadata['run_id'], 'test')

    def test_preferred_result_is_served_and_alternative_is_preserved(self):
        sources = []
        for label in ('citation', 'background'):
            run = self.root / label
            run.mkdir()
            config = {'input_digest': self.manifest['sha256'], 'selected_range': [0, 3]}
            records.save(run / 'config.json', config)
            with closing(Checkpoints(run, config=config)) as checkpoint:
                checkpoint.save({'index': 0, 'attempt': 1, 'status': 'success',
                                 'classification': {'level_1': label, 'reasoning': label},
                                 'overrides': []})
            sources.append((self.data, run))
        report = serving.build(sources, self.output, 'test')
        self.assertEqual(report['conflict_alternatives'], 1)
        with closing(corpus.connect(self.output, readonly=True)) as db:
            selected, = db.execute('SELECT annotation FROM evidence_provenance').fetchone()
            alternative, = db.execute('SELECT annotation FROM conflicts').fetchone()
        self.assertEqual(json.loads(selected)['level_1'], 'citation')
        self.assertEqual(json.loads(alternative)['level_1'], 'background')
        with self.assertRaises(FileExistsError):
            serving.build(sources, self.output, 'test')

    def test_mismatched_checkpoint_is_rejected(self):
        run = self.root / 'run'
        run.mkdir()
        records.save(run / 'config.json', {'input_digest': 'another-dataset',
                                           'selected_range': [0, 1]})
        with self.assertRaisesRegex(ValueError, 'selected dataset'):
            serving.build([(self.data, run)], self.output, 'test')
        self.assertFalse(self.output.exists())
