"""Public CLI, transport, policy parity, and deployment contracts."""
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from indra_evidence_provenance import cli, client, deployment, policy, prompts, records, runner
from test_runner import statement, response

ROOT = Path(__file__).resolve().parents[2]


class InterfaceTests(unittest.TestCase):
    def test_frozen_v7_payloads_from_original_scripts(self):
        fixture = records.load(Path(__file__).parent / 'fixtures/v7_payloads.json')
        self.assertEqual(records.digest(prompts.SYSTEM_PROMPT), fixture['system_prompt_sha256'])
        self.assertEqual(records.digest(policy.CLASSIFICATION_SCHEMA), fixture['schema_sha256'])
        for case in fixture['cases']:
            evidences = [fixture['evidences'][i] for i in case['evidences']]
            stmt = {'statement_english': fixture['statement_english'], 'evidences': evidences}
            if case['batch']:
                stmt['batch_items'] = [{'statement_english': stmt['statement_english'], 'evidence': e}
                                       for e in evidences]
            self.assertEqual(records.digest(client.payload_for(stmt, fixture['config'])),
                             case['payload_sha256'])

    def test_rules_sparse_other_fields_and_nulling(self):
        row = json.loads(response()['choices'][0]['message']['content'])['classifications'][0]
        row.update(level_1='primary_data', level_2='experimental',
                   level_3_dim_a='observational', level_3_dim_b='omics_scale')
        changed, overrides = policy.apply_deterministic_overrides(copy.deepcopy(row),
            policy.extract_deterministic_features('We found PTEN knockdown changed AKT.'))
        self.assertEqual(changed['level_3_dim_a'], 'loss_of_function')
        self.assertEqual(changed['level_3_dim_b'], 'other')
        self.assertEqual(changed['level_3_dim_b_other'], 'unspecified high-throughput omics assay subtype')
        self.assertNotIn('level_1_other', changed)
        self.assertTrue(policy.validate_classification(changed)[0])
        changed, overrides = policy.apply_deterministic_overrides(row,
            policy.extract_deterministic_features('We previously showed this result.'))
        self.assertEqual(changed['level_1'], 'citation')
        self.assertIsNone(changed['level_2'])
        self.assertIsNone(changed['level_3_dim_a'])
        self.assertTrue(overrides)

    def test_profile_overrides_and_typos(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'profile.json'
            records.save(path, {'model': 'example/model', 'workers': 8, 'reasoning_effort': 'low'})
            args = SimpleNamespace(config=path, limit=0, workers=16)
            self.assertEqual(cli.resolve_run(args).workers, 16)
            records.save(path, {'model': 'example/model', 'wokers': 8})
            with self.assertRaisesRegex(ValueError, 'Unknown'):
                cli.profile(path)
            records.save(path, {'model': 'example/model', 'reasoning_effort': 'low',
                                'chat_template_kwargs': {'thinking': False}})
            with self.assertRaisesRegex(ValueError, 'not both'):
                cli.resolve_run(SimpleNamespace(config=path, limit=0))

    def test_prepare_subset_export_preserves_all_context_and_unresolved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = {'statements': [statement(), statement()]}
            corpus['statements'][1]['evidences'].append(copy.deepcopy(statement()['evidences'][0]))
            corpus['statements'][1]['evidences'][1]['extra_metadata'] = {'keep': 'all'}
            records.save(root / 'source.json', corpus)
            self.assertEqual(cli.main(['prepare', '--input', str(root / 'source.json'),
                                      '--data', str(root / 'data')]), 0)
            self.assertEqual(records.load(root / 'data/input.json'), corpus)
            out = root / 'run'
            (out / 'attempts').mkdir(parents=True)
            records.save(out / 'config.json', {'input_digest': records.digest(corpus), 'selected_indices': [2]})
            coverage = records.export(root / 'data', out)
            self.assertEqual(coverage['unresolved_indices'], [2])
            self.assertFalse(coverage['complete'])
            exported = records.load(out / 'classified.json')['statements']
            self.assertEqual(len(exported), 1)
            ev = exported[0]['classified_evidences'][0]
            self.assertEqual((ev['sentence_index'], ev['evidence_index']), (2, 1))
            self.assertEqual(ev['extra_metadata'], {'keep': 'all'})
            self.assertEqual(ev['abstract'], statement()['evidences'][0]['abstract'])
            with self.assertRaises(ValueError):
                records.export(root / 'data', out, 'config.json')

    def test_http_authentication_proxy_and_optional_version(self):
        handle = MagicMock()
        handle.__enter__.return_value.read.return_value = b'{"ok":true}'
        opener = MagicMock()
        opener.open.return_value = handle
        with patch.dict(os.environ, {'TEST_LLM_KEY': 'fixture-secret'}), \
             patch.object(client.urllib.request, 'build_opener', return_value=opener) as build:
            client.api('https://example.org/v1', '/models', api_key_env='TEST_LLM_KEY')
            self.assertEqual(build.call_args.args, ())
            request = opener.open.call_args.args[0]
            self.assertEqual(request.get_header('Authorization'), 'Bearer fixture-secret')
            client.api('http://127.0.0.1:18000/v1', '/models')
            self.assertEqual(len(build.call_args.args), 1)
        with patch.object(client, 'api', side_effect=urllib.error.HTTPError(
                'http://unused', 404, 'missing', {}, io.BytesIO())):
            self.assertIsNone(client.server_version('http://unused/v1'))
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            client.api('http://unused/v1', '/models', api_key_env='MISSING')

    def test_profiles_emit_the_existing_model_request_settings(self):
        expected = {'gpt_oss_120b': {'reasoning_effort': 'low'},
                    'qwen36_35b': {'chat_template_kwargs': {'enable_thinking': False}},
                    'deepseek_v4_flash_0731': {'chat_template_kwargs': {'thinking': False}}}
        for name, settings in expected.items():
            cfg = {**cli.DEFAULTS, **cli.profile(ROOT / f'configs/classification/{name}.json')}
            payload = client.payload_for(statement(), cfg)
            for key, value in settings.items():
                self.assertEqual(payload[key], value)
            if 'chat_template_kwargs' in settings:
                self.assertNotIn('reasoning_effort', payload)

    def test_deployment_gpu_guard_concurrency_and_compatibility(self):
        with patch.dict(os.environ, {'SLURM_JOB_ID': 'fixture', 'CUDA_VISIBLE_DEVICES': '0'}):
            cfg = cli.profile(ROOT / 'configs/classification/gpt_oss_120b.json')
            cmd = deployment.server_command(cfg, cfg['model_revision'], 16)
            self.assertEqual(cmd[cmd.index('--max-num-seqs') + 1], '16')
            cfg = cli.profile(ROOT / 'configs/classification/deepseek_v4_flash_0731.json')
            with self.assertRaisesRegex(ValueError, '2 visible'):
                deployment.server_command(cfg, cfg['model_revision'], 8)
            os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
            cmd = deployment.server_command(cfg, cfg['model_revision'], 8)
            self.assertIn('/usr/local/cuda-13.0/compat', cmd)
            self.assertIn('marlin', cmd)
            cfg['server']['extra_args'].append('--port=9000')
            with self.assertRaises(ValueError):
                deployment.server_command(cfg, cfg['model_revision'], 8)

    def test_cleanup_escalates_only_its_process_group(self):
        process = MagicMock(pid=123456)
        process.wait.side_effect = [subprocess.TimeoutExpired('fixture', 30), 0]
        with patch.object(deployment.os, 'killpg') as kill:
            deployment.stop(process)
        self.assertEqual([c.args[0] for c in kill.call_args_list], [123456, 123456])

    def test_failed_server_never_starts_classifier(self):
        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(data=Path(temp), output=Path(temp), config=Path('fixture'), batch_size=1)
            server = MagicMock()
            server.poll.return_value = 1
            with patch.object(deployment.subprocess, 'Popen', return_value=server) as spawn, \
                 patch.object(deployment, 'stop') as stop, \
                 patch.object(deployment.socket, 'socket'), patch.object(deployment.signal, 'signal'):
                with self.assertRaisesRegex(RuntimeError, 'Server exited'):
                    deployment.job(args, ['fixture'], {}, 'a' * 40, 16)
            self.assertEqual(spawn.call_count, 1)
            stop.assert_called_with(server)


if __name__ == '__main__':
    unittest.main()
