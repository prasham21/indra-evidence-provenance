"""Offline contract tests; no model server or private input files required."""
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error

from indra_evidence_provenance import runner, records, prompts, client, evaluation
from indra_evidence_provenance.cli import DEFAULTS


def statement(text='PTEN has several biological functions.'):
    return {'statement_english': 'PTEN regulates AKT.', 'statement_hash': '123',
            'evidences': [{'evidence_text': text, 'abstract': 'Context ' * 400,
                           'pmid': '12345', 'source_api': 'reach', 'paper_title': 'Title'}]}


def response():
    row = {key: None for key in client.schema()['properties']['classifications']['items']['required']}
    row.update(evidence_index=0, level_1='background', level_1_confidence='high',
               reasoning='General biological context without an experimental result.')
    return {'choices': [{'finish_reason': 'stop', 'message': {
        'reasoning': 'Internal reasoning is separate.',
        'content': json.dumps({'classifications': [row]})}}],
        'usage': {'prompt_tokens': 100, 'completion_tokens': 150}}


def config():
    return {'model': 'openai/gpt-oss-120b', 'base_url': 'http://unused/v1',
            'max_tokens': 4096, 'timeout': 180, 'reasoning_effort': 'low', 'context_preflight': True}


class ContractTests(unittest.TestCase):
    def test_end_to_end_resume_comparison_and_manifest_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, output = root / 'data', root / 'output'
            data.mkdir()
            stmt = statement()
            corpus = {'statements': [stmt]}
            row = json.loads(response()['choices'][0]['message']['content'])['classifications'][0]
            expected = dict(row, **stmt['evidences'][0], sentence_index=19)
            expected['reasoning'] = 'REFERENCE_CANARY_NEVER_SEND'
            ref = {'statements': [dict(stmt, classified_evidences=[expected])], 'metadata': {'elapsed_seconds': 12}}
            runner.save(data / 'input.json', corpus)
            runner.save(data / 'selection.json', {'order': [0]})
            runner.save(data / 'reference_gpt.json', ref)
            args = SimpleNamespace(data=data, output=output, limit=0, workers=1,
                base_url='http://unused/v1', model='openai/gpt-oss-120b', model_revision='fixture',
                max_tokens=4096, reasoning_effort='low', timeout=180, prefix_caching='off')
            for k, v in DEFAULTS.items():
                if not hasattr(args, k): setattr(args, k, v)
            generations = []
            def api(base, route, payload=None, *a, **kw):
                if route == '/models':
                    return {'data': [{'id': args.model}]}
                if route == '/version':
                    return {'version': '0.26.0'}
                if route == '/metrics':
                    return '# fixture metrics\n'
                self.assertEqual(route, '/chat/completions')
                self.assertNotIn('REFERENCE_CANARY_NEVER_SEND', json.dumps(payload))
                generations.append(payload)
                return response()
            with patch.object(runner, 'api', side_effect=api), patch.object(runner, 'server_version', return_value=None):
                self.assertEqual(runner.run(args), 0)
                self.assertEqual(runner.run(args), 0)
                self.assertEqual(len(generations), 1)
                report = evaluation.evaluate(data, output, data / 'reference_gpt.json')
                self.assertEqual(report['valid_sentences'], 1)
                self.assertEqual(report['exact_agreement_valid'], 1)
                self.assertEqual(report['speed']['cached_tokens_reported'], [None])
                args.max_tokens = 8192
                with self.assertRaisesRegex(ValueError, 'configuration changed'):
                    runner.run(args)

    def test_final_content_not_reasoning_and_finish_reason(self):
        result = response()
        raw, rows, _ = client.parse(result, statement())
        self.assertEqual(rows[0]['level_1'], 'background')
        for reason in ['length', 'tool_calls', 'content_filter', None]:
            result['choices'][0]['finish_reason'] = reason
            with self.assertRaises(ValueError):
                client.parse(result, statement())
        result = response()
        result['choices'][0]['message']['content'] = None
        with self.assertRaises(ValueError):
            client.parse(result, statement())

    def test_duplicate_missing_index_and_long_rationale(self):
        for variant in ['duplicate', 'missing', 'index', 'long']:
            result = response()
            body = json.loads(result['choices'][0]['message']['content'])
            if variant == 'duplicate':
                body['classifications'] *= 2
            elif variant == 'missing':
                body['classifications'] = []
            elif variant == 'index':
                body['classifications'][0]['evidence_index'] = 1
            else:
                body['classifications'][0]['reasoning'] = 'x' * 241
            result['choices'][0]['message']['content'] = json.dumps(body)
            with self.assertRaises(ValueError):
                client.parse(result, statement())

    def test_original_prompt_and_override_reused(self):
        stmt = statement('Previous studies report that PTEN regulates AKT [12].')
        payload = client.payload_for(stmt, config())
        self.assertEqual(payload['messages'][1]['content'],
                         prompts.build_user_prompt(stmt['statement_english'], stmt['evidences']))
        self.assertTrue(payload['messages'][0]['content'].startswith(prompts.SYSTEM_PROMPT))
        raw, rows, changes = client.parse(response(), stmt)
        self.assertEqual(raw[0]['level_1'], 'background')
        self.assertEqual(rows[0]['level_1'], 'citation')
        self.assertTrue(changes)

    def test_retry_feedback_fixed_budget_and_resume(self):
        bad = response()
        bad['choices'][0]['finish_reason'] = 'length'
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / 'attempts').mkdir()
            with patch.object(runner, 'api', side_effect=[bad, response()]) as api, patch.object(runner.time, 'sleep'):
                self.assertEqual(runner.process(0, statement(), config(), out), (True, False))
                first, second = [call.args[2] for call in api.call_args_list]
                self.assertEqual(first['max_tokens'], second['max_tokens'])
                self.assertNotEqual(first['seed'], second['seed'])
                self.assertIn('Previous attempt failed validation', second['messages'][1]['content'])
                self.assertEqual(first['messages'][0], second['messages'][0])
                self.assertEqual(runner.process(0, statement(), config(), out), (True, False))
                self.assertEqual(api.call_count, 2)

    def test_transient_backoff_and_fatal_config_error(self):
        for code in [503, 400]:
            with tempfile.TemporaryDirectory() as temp:
                out = Path(temp)
                (out / 'attempts').mkdir()
                error = urllib.error.HTTPError('http://unused', code, 'test', {}, io.BytesIO(b'error'))
                with patch.object(runner, 'api', side_effect=[error, response()]) as api, patch.object(runner.time, 'sleep') as sleep:
                    result = runner.process(0, statement(), config(), out)
                    self.assertEqual(result, (True, False) if code == 503 else (False, True))
                    self.assertEqual(api.call_count, 2 if code == 503 else 1)
                    self.assertEqual(sleep.call_count, 1 if code == 503 else 0)

    def test_started_checkpoint_precedes_network_and_exhausted_stays_failed(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / 'attempts').mkdir()
            def failing(*args, **kwargs):
                attempts = [records.load(p) for p in (out / 'attempts').glob('*.json')]
                self.assertEqual(sum(r['status'] == 'started' for r in attempts), 1)
                raise OSError('connection reset')
            with patch.object(runner, 'api', side_effect=failing) as api, patch.object(runner.time, 'sleep'):
                self.assertEqual(runner.process(0, statement(), config(), out), (False, False))
                self.assertEqual(api.call_count, 3)
                runner.process(0, statement(), config(), out)
                self.assertEqual(api.call_count, 3)

    def test_interrupted_attempt_is_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / 'attempts').mkdir()
            runner.save(out / 'attempts/000000.01.json', {'index': 0, 'attempt': 1, 'status': 'started'})
            with patch.object(runner, 'api', return_value=response()) as api, patch.object(runner.time, 'sleep'):
                self.assertEqual(runner.process(0, statement(), config(), out), (True, False))
                self.assertEqual(api.call_count, 1)
            self.assertTrue((out / 'attempts/000000.02.json').exists())


if __name__ == '__main__':
    unittest.main()
