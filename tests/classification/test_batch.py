"""Offline tests for cross-statement batching and legacy result compatibility."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from indra_evidence_provenance import runner, records, prompts, client, evaluation
from indra_evidence_provenance.cli import DEFAULTS
from test_runner import statement, response, config


def batch(indices):
    items = [{'statement_english': f'Statement {i}',
              'evidence': statement()['evidences'][0]} for i in indices]
    return {'indices': indices, 'batch_items': items,
            'evidences': [item['evidence'] for item in items]}


def completion(size):
    result = response()
    row = json.loads(result['choices'][0]['message']['content'])['classifications'][0]
    rows = [dict(row, evidence_index=i, reasoning=f'Context for evidence {i}') for i in range(size)]
    result['choices'][0]['message']['content'] = json.dumps({'classifications': rows[::-1]})
    return result


class BatchTests(unittest.TestCase):
    def test_single_sentence_qwen_run_with_16_workers_and_named_export(self):
        with tempfile.TemporaryDirectory() as temp:
            data, out = Path(temp) / 'data', Path(temp) / 'out'
            data.mkdir()
            runner.save(data / 'input.json', {'statements': [statement() for _ in range(17)]})
            runner.save(data / 'selection.json', {'order': list(range(17))})
            args = SimpleNamespace(data=data, output=out, limit=0, workers=16, batch_size=1,
                base_url='http://unused/v1', model='Qwen/Qwen3.6-35B-A3B', model_revision='fixture',
                max_tokens=4096, reasoning_effort='low', chat_template_kwargs={'enable_thinking': False}, timeout=180, prefix_caching='off')
            for k, v in DEFAULTS.items():
                if not hasattr(args, k): setattr(args, k, v)
            args.context_preflight = True
            if args.chat_template_kwargs: args.reasoning_effort = None
            def api(base, route, payload=None, *a, **kw):
                if route == '/models':
                    return {'data': [{'id': args.model}]}
                if route == '/version':
                    return {'version': 'fixture'}
                if route == '/metrics':
                    return '# fixture'
                self.assertEqual(route, '/chat/completions')
                self.assertNotIn('reasoning_effort', payload)
                self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
                return completion(1)
            with patch.object(runner, 'api', side_effect=api), patch.object(runner, 'server_version', return_value=None):
                self.assertEqual(runner.run(args), 0)
                self.assertEqual(runner.run(args), 0)
            cfg = records.load(out / 'config.json')
            self.assertEqual((cfg['workers'], cfg['chat_template_kwargs'], cfg['reasoning_effort']), (16, {'enable_thinking': False}, None))
            self.assertEqual(len(list((out / 'attempts').glob('*.json'))), 17)
            records.export(data, out, 'pten_classified_qwen36_35b_full.json')
            coverage = records.load(out / 'coverage.json')
            self.assertTrue(coverage['complete'])
            self.assertEqual(coverage['result_file'], 'pten_classified_qwen36_35b_full.json')

    def test_qwen_thinking_setting_matches_tokenization_and_completion(self):
        cfg = dict(config(), model='Qwen/Qwen3.6-35B-A3B', chat_template_kwargs={'enable_thinking': False}, workers=16)
        stmt = batch([0, 1])
        payload = client.payload_for(stmt, cfg)
        self.assertNotIn('reasoning_effort', payload)
        self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
        self.assertEqual(client.payload_for(stmt, config())['reasoning_effort'], 'low')
        calls = []
        def api(base, route, payload=None, timeout=180, text=False, **kw):
            calls.append((route, payload))
            if route == '/tokenize':
                return {'count': 1000, 'max_model_len': 65536}
            return completion(2)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / 'attempts').mkdir()
            with patch.object(runner, 'api', side_effect=api), patch.object(runner, 'server_version', return_value=None):
                self.assertEqual(runner.process(0, stmt, cfg, out), (True, False))
        self.assertEqual(calls[0][1]['chat_template_kwargs'], calls[1][1]['chat_template_kwargs'])

    def test_prompt_uses_historical_batch_builder_and_schema(self):
        stmt = batch([10, 11, 12])
        payload = client.payload_for(stmt, config())
        self.assertEqual(payload['messages'][1]['content'],
                         prompts.build_batch_user_prompt(stmt['batch_items']))
        arr = payload['response_format']['json_schema']['schema']['properties']['classifications']
        self.assertEqual((arr['minItems'], arr['maxItems']), (3, 3))
        raw, rows, _ = client.parse(completion(3), stmt)
        self.assertEqual([r['evidence_index'] for r in rows], [0, 1, 2])
        self.assertEqual(raw[2]['reasoning'], 'Context for evidence 2')

    def test_invalid_batch_indices_length_and_rationale(self):
        for variant in ('missing', 'duplicate', 'extra', 'long', 'truncated'):
            result = completion(3)
            body = json.loads(result['choices'][0]['message']['content'])
            if variant == 'missing':
                body['classifications'].pop()
            elif variant == 'duplicate':
                body['classifications'][0]['evidence_index'] = 0
            elif variant == 'extra':
                body['classifications'].append(dict(body['classifications'][0], evidence_index=3))
            elif variant == 'long':
                body['classifications'][1]['reasoning'] = 'x' * 241
            else:
                result['choices'][0]['finish_reason'] = 'length'
            result['choices'][0]['message']['content'] = json.dumps(body)
            with self.assertRaises(ValueError, msg=variant):
                client.parse(result, batch([4, 5, 6]))

    def test_context_failure_stops_before_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / 'attempts').mkdir()
            with patch.object(runner, 'api', return_value={'count': 15000, 'max_model_len': 16384}) as api:
                self.assertEqual(runner.process(0, batch([0, 1]), config(), out), (False, True))
                self.assertEqual(api.call_count, 1)
                self.assertEqual(api.call_args.args[1], '/tokenize')

    def test_full_run_short_last_batch_resume_export_and_token_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, out = root / 'data', root / 'out'
            data.mkdir()
            # Duplicate text must remain distinct evidence occurrences.
            corpus = {'statements': [statement() for _ in range(26)]}
            row = json.loads(response()['choices'][0]['message']['content'])['classifications'][0]
            ref = {'statements': [dict(s, classified_evidences=[dict(
                row, **s['evidences'][0], sentence_index=i)]) for i, s in enumerate(corpus['statements'])]}
            runner.save(data / 'input.json', corpus)
            runner.save(data / 'reference_gpt.json', ref)
            runner.save(data / 'selection.json', {'order': list(range(26))})
            args = SimpleNamespace(data=data, output=out, limit=0, workers=1, batch_size=25,
                base_url='http://unused/v1', model='openai/gpt-oss-120b', model_revision='fixture',
                max_tokens=16384, reasoning_effort='low', timeout=180, prefix_caching='on')
            sizes = []
            for k, v in DEFAULTS.items():
                if not hasattr(args, k): setattr(args, k, v)
            args.context_preflight = True
            if args.chat_template_kwargs: args.reasoning_effort = None
            def api(base, route, payload=None, *a, **kw):
                if route == '/models':
                    return {'data': [{'id': args.model}]}
                if route == '/version':
                    return {'version': 'fixture'}
                if route == '/metrics':
                    return '# fixture'
                if route == '/tokenize':
                    return {'count': 12000, 'max_model_len': 65536}
                size = payload['response_format']['json_schema']['schema']['properties']['classifications']['maxItems']
                sizes.append(size)
                return completion(size)
            with patch.object(runner, 'api', side_effect=api), patch.object(runner, 'server_version', return_value=None):
                self.assertEqual(runner.run(args), 0)
                self.assertEqual(runner.run(args), 0)
            self.assertEqual(sizes, [25, 1])
            report = evaluation.evaluate(data, out, data / 'reference_gpt.json')
            self.assertEqual(report['valid_sentences'], 26)
            self.assertEqual(report['attempts'], 2)
            self.assertEqual(report['speed']['completion_tokens_including_reasoning'], 300)
            records.export(data, out, 'pten_classified_gpt_oss_120b_full.json')
            exported = records.load(out / 'pten_classified_gpt_oss_120b_full.json')
            for i, stmt in enumerate(exported['statements']):
                ev = stmt['classified_evidences'][0]
                self.assertEqual(ev['sentence_index'], i)
                self.assertEqual(ev['evidence_index'], 0)
                self.assertEqual(ev['abstract'], corpus['statements'][i]['evidences'][0]['abstract'])
                self.assertEqual(ev['reasoning'], f'Context for evidence {i % 25}')

    def test_duplicate_success_rejected_and_old_records_readable(self):
        old = {'status': 'success', 'index': 7, 'classification': {}, 'overrides': []}
        self.assertEqual(records.successful_records([old])[7], old)
        with self.assertRaises(ValueError):
            records.successful_records([old, copy.deepcopy(old)])


if __name__ == '__main__':
    unittest.main()
