"""Disk-backed preparation, recovery, and disjoint-shard contracts."""
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import pickle
import os
import signal
import subprocess
import sys
import time
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from indra_evidence_provenance import cli, corpus, records, runner, storage, deployment
from test_runner import statement, response


class StorageTests(unittest.TestCase):
    def prepare(self, root):
        statements = [statement(), statement()]
        statements[0]['statement_hash'] = 'a'
        statements[1]['statement_hash'] = 'b'
        statements[0]['evidences'] *= 3
        statements[1]['evidences'] *= 2
        statements[0]['evidences'].insert(1, {'evidence_text': None, 'metadata': {'keep': 1}})
        statements[1]['evidences'][0] = dict(statements[1]['evidences'][0], custom={'nested': [1,2]})
        source = root / 'source.jsonl'
        source.write_text('\n'.join(json.dumps(s) for s in statements))
        data = root / 'data'
        corpus.prepare(source, data, shard_size=3)
        return data

    def args(self, data, output, shard=0, work=None):
        return SimpleNamespace(**{**cli.DEFAULTS, 'model':'fixture', 'workers':3,
            'data':data,'output':output,'limit':0,'shard_index':shard,'shard_size':None,'work_dir':work})

    def api(self, base, route, *a, **kw):
        if route == '/models':return {'data':[{'id':'fixture'}]}
        if route == '/metrics':return 'fixture'
        return response()

    def test_prepare_retains_occurrences_missing_text_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            data = self.prepare(Path(temp))
            ds = storage.Dataset(data)
            rows = list(ds.rows(0,5))
            self.assertEqual(ds.manifest['eligible'],5)
            self.assertEqual(ds.manifest['total_evidence'],6)
            self.assertEqual([r[3] for r in rows],[0,2,3,4,5])
            self.assertEqual([r[2] for r in rows],[0,2,3,0,1])
            self.assertEqual(rows[3][1]['evidences'][0]['custom'],{'nested':[1,2]})
            self.assertEqual(ds.db.execute('SELECT count(*) FROM papers').fetchone()[0],1)
            ds.close()

    def test_two_shards_resume_and_streamed_merged_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);data = self.prepare(root)
            outputs = [root/'run0',root/'run1']
            with patch.object(runner,'api',side_effect=self.api) as api, patch.object(runner,'server_version',return_value=None):
                for i,out in enumerate(outputs):
                    args = self.args(data,out,i,root/f'local{i}')
                    self.assertEqual(runner.run(args),0)
                    args.work_dir = root/f'resume{i}'
                    self.assertEqual(runner.run(args),0)
                self.assertEqual(sum(c.args[1]=='/chat/completions' for c in api.call_args_list),5)
            for out in outputs:
                self.assertFalse(list((out/'attempts').glob('*.json')))
                self.assertTrue((out/'results.sqlite').exists())
            storage.merge(data,outputs,root/'merged')
            coverage = storage.export(data,root/'merged')
            self.assertTrue(coverage['complete'])
            result=records.load(root/'merged/classified.json')['statements']
            self.assertEqual(len(result),2)
            self.assertEqual([e['original_evidence_id'] for s in result for e in s['classified_evidences']],[0,2,3,4,5])
            self.assertEqual(result[1]['classified_evidences'][0]['custom'],{'nested':[1,2]})
            with self.assertRaisesRegex(ValueError,'overlap'):
                storage.merge(data,[outputs[0],outputs[0]],root/'duplicate')
            with self.assertRaisesRegex(ValueError,'cover'):
                storage.merge(data,[outputs[0]],root/'missing')

    def test_interrupted_attempt_snapshot_resume_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'run';out.mkdir()
            checkpoint=storage.Checkpoints(out,root/'local')
            checkpoint.save({'index':0,'attempt':1,'status':'started'})
            checkpoint.close()
            checkpoint=storage.Checkpoints(out,root/'resume')
            with patch.object(runner,'api',return_value=response()) as api,patch.object(runner.time,'sleep'):
                self.assertEqual(runner.process(0,statement(),{**cli.DEFAULTS,'model':'fixture'},out,checkpoint),(True,False))
                self.assertEqual(checkpoint.history(0)[-1]['attempt'],2)
                self.assertEqual(runner.process(0,statement(),{**cli.DEFAULTS,'model':'fixture'},out,checkpoint),(True,False))
                self.assertEqual(api.call_count,1)
            event=checkpoint.history(0)[-1]
            with self.assertRaises(sqlite3.IntegrityError):checkpoint.save(event)
            self.assertEqual(checkpoint.completed(),{0})
            checkpoint.close()

    def test_changed_data_and_missing_context_fail_before_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=self.prepare(root)
            with closing(sqlite3.connect(data/'dataset.sqlite')) as db, db:
                db.execute("UPDATE papers SET status='pending'")
            with self.assertRaisesRegex(ValueError,'changed'):storage.Dataset(data)
            corpus.seal(data,3)
            with patch.object(runner,'api') as api,self.assertRaisesRegex(ValueError,'context'):
                runner.run(self.args(data,root/'run'))
            api.assert_not_called()

    def test_merge_refuses_incomplete_shard(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=self.prepare(root);outputs=[root/'a',root/'b']
            with patch.object(runner,'api',side_effect=self.api),patch.object(runner,'server_version',return_value=None):
                for i,out in enumerate(outputs):runner.run(self.args(data,out,i))
            with closing(sqlite3.connect(outputs[1]/'results.sqlite')) as db, db:db.execute('DELETE FROM results WHERE idx=4')
            with self.assertRaisesRegex(ValueError,'Incomplete'):storage.merge(data,outputs,root/'merged')
            self.assertFalse((root/'merged').exists())

    def test_stop_prevents_new_attempt_and_retry_budget_survives_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);store=storage.Checkpoints(out)
            stop=threading.Event();stop.set()
            with patch.object(runner,'api') as api:
                self.assertEqual(runner.process(0,statement(),cli.DEFAULTS,out,store,stop),(False,False))
                api.assert_not_called()
            bad=response();bad['choices'][0]['finish_reason']='length'
            with patch.object(runner,'api',return_value=bad) as api,patch.object(runner.time,'sleep'):
                cfg={**cli.DEFAULTS,'model':'fixture'}
                runner.process(0,statement(),cfg,out,store)
                runner.process(0,statement(),cfg,out,store)
                self.assertEqual(api.call_count,2)
            store.close()

    def test_context_fetch_is_resumable_and_missing_abstract_is_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=self.prepare(root)
            with closing(sqlite3.connect(data/'dataset.sqlite')) as db, db:db.execute("UPDATE papers SET status='pending',abstract=NULL")
            corpus.seal(data,3)
            with patch.object(corpus,'fetch_pubmed',side_effect=OSError('offline')),patch('time.sleep'):
                with self.assertRaises(RuntimeError):corpus.papers(data,fetch=True)
            self.assertEqual(records.load(data/'dataset.json')['paper_status'],{'fetch_error':1})
            with patch.object(corpus,'fetch_pubmed',return_value={'12345':('Title',None)}) as fetch,patch('time.sleep'):
                corpus.papers(data,fetch=True)
                corpus.papers(data,fetch=True)
                self.assertEqual(fetch.call_count,1)
            self.assertEqual(records.load(data/'dataset.json')['paper_status'],{'no_abstract':1})

    def test_invalid_publication_id_is_preserved_without_repeated_fetch(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);s=statement();s['evidences'][0].update(pmid='PMC123',abstract=None)
            source=root/'source.jsonl';source.write_text(json.dumps(s)+'\n')
            corpus.prepare(source,root/'data')
            with patch.object(corpus,'fetch_pubmed') as fetch:
                corpus.papers(root/'data',fetch=True)
                fetch.assert_not_called()
            self.assertEqual(records.load(root/'data/dataset.json')['paper_status'],{'invalid_id':1})
            ds=storage.Dataset(root/'data')
            self.assertEqual(next(ds.rows(0,1))[1]['evidences'][0]['pmid'],'PMC123')
            ds.close()

    def test_publication_id_in_text_refs_is_used_without_losing_original(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);s=statement();s['evidences'][0]['text_refs']={'PMID':'12345'}
            del s['evidences'][0]['pmid']
            source=root/'source.jsonl';source.write_text(json.dumps(s)+'\n')
            corpus.prepare(source,root/'data')
            ds=storage.Dataset(root/'data')
            row=next(ds.rows(0,1))[1]['evidences'][0]
            self.assertEqual(row['pmid'],'12345')
            self.assertIsNone(row['original_pmid'])
            raw=json.loads(ds.db.execute('SELECT payload FROM evidence').fetchone()[0])
            self.assertNotIn('pmid',raw)
            ds.close()

    def test_array_tasks_use_separate_ports_outputs_and_matching_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=self.prepare(root)
            with patch.dict(os.environ,{'SLURM_JOB_ID':'123','CUDA_VISIBLE_DEVICES':'0'}), \
                 patch.object(deployment,'container',return_value=['apptainer']), \
                 patch.object(deployment,'job',return_value=0) as job:
                for index in (0,1):
                    with patch.dict(os.environ,{'SLURM_ARRAY_TASK_ID':str(index)}):
                        result=deployment.main(['job','--config','configs/classification/gpt_oss_120b.json',
                            '--data',str(data),'--output',str(root/'run'),'--workers','32'])
                    self.assertEqual(result,0)
                    args,command,config,revision,workers=job.call_args.args
                    self.assertEqual(args.output.name,f'shard-{index:05d}')
                    self.assertEqual(command[command.index('--port')+1],str(18000+index))
                    self.assertEqual(command[command.index('--max-num-seqs')+1],'32')
                    self.assertEqual(config['base_url'],f'http://127.0.0.1:{18000+index}/v1')
                    self.assertEqual(workers,32)

    def test_sigterm_stops_submission_and_resume_completes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=self.prepare(root);out=root/'run';marker=root/'started'
            code = """
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
from indra_evidence_provenance import runner,cli
from test_runner import response
root=Path(sys.argv[1])
def api(base,route,*a,**kw):
    if route=='/models':return {'data':[{'id':'fixture'}]}
    if route=='/metrics':return 'fixture'
    (root/'started').write_text('ready')
    time.sleep(.2)
    return response()
runner.api=api
runner.server_version=lambda *a,**kw:None
args=SimpleNamespace(**{**cli.DEFAULTS,'model':'fixture','workers':1,'limit':0,
    'data':root/'data','output':root/'run','shard_index':0,'shard_size':5,'work_dir':root/'local'})
sys.exit(runner.run(args))
"""
            env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(Path('src').resolve()),str(Path('tests/classification').resolve())]))
            child=subprocess.Popen([sys.executable,'-c',code,str(root)],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            try:
                deadline=time.monotonic()+10
                while not marker.exists() and child.poll() is None and time.monotonic()<deadline:time.sleep(.01)
                self.assertTrue(marker.exists())
                child.send_signal(signal.SIGTERM)
                _,err=child.communicate(timeout=10)
                self.assertEqual(child.returncode,143,err.decode())
            finally:
                if child.poll() is None:child.kill();child.wait()
            checkpoint=storage.Checkpoints(out,root/'inspect')
            self.assertEqual(checkpoint.completed(),{0})
            checkpoint.close()
            args=self.args(data,out,work=root/'resume');args.workers=1;args.shard_size=5
            with patch.object(runner,'api',side_effect=self.api) as api,patch.object(runner,'server_version',return_value=None):
                self.assertEqual(runner.run(args),0)
                self.assertEqual(sum(c.args[1]=='/chat/completions' for c in api.call_args_list),4)

    def test_hard_exit_recovers_last_consistent_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out=root/'run';out.mkdir()
            code = """
import os,sys
from pathlib import Path
from indra_evidence_provenance.storage import Checkpoints
root=Path(sys.argv[1]);s=Checkpoints(root/'run',root/'local')
s.save({'index':0,'attempt':1,'status':'started'})
s.backup(force=True)
s.save({'index':1,'attempt':1,'status':'started'})
os._exit(9)
"""
            result=subprocess.run([sys.executable,'-c',code,str(root)],env=dict(os.environ,PYTHONPATH=str(Path('src').resolve())))
            self.assertEqual(result.returncode,9)
            s=storage.Checkpoints(out,root/'restore')
            self.assertEqual(len(s.history(0)),1)
            self.assertEqual(s.history(1),[])
            s.close()

    def test_checkpoint_identity_and_configuration_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            store=storage.Checkpoints(out,config={'data':'one'})
            store.close()
            with self.assertRaisesRegex(ValueError,'another run'):
                storage.Checkpoints(out,config={'data':'two'})

    @unittest.skipUnless(importlib.util.find_spec('indra'), 'INDRA not installed')
    def test_pubmed_uses_indra_metadata_without_prepending_title(self):
        records = {'1': {'title': 'Title', 'abstract': 'Abstract.'},
                   '2': {'title': 'No abstract', 'abstract': ''}}
        with patch('indra.literature.pubmed_client.get_metadata_for_ids',
                   return_value=records) as fetch:
            self.assertEqual(corpus.fetch_pubmed(['1', '2']),
                             {'1': ('Title', 'Abstract.'), '2': ('No abstract', None)})
        fetch.assert_called_once_with(['1', '2'], get_abstracts=True, prepend_title=False)

    @unittest.skipUnless(importlib.util.find_spec('indra'), 'INDRA not installed')
    def test_pubmed_failure_is_not_missing_metadata(self):
        from xml.etree.ElementTree import ParseError
        with patch('indra.literature.pubmed_client.get_metadata_for_ids', return_value=None):
            with self.assertRaises(OSError):
                corpus.fetch_pubmed(['1'])
        with patch('indra.literature.pubmed_client.get_metadata_for_ids', return_value={}):
            self.assertEqual(corpus.fetch_pubmed(['1']), {})
        with patch('indra.literature.pubmed_client.get_metadata_for_ids', side_effect=ParseError()):
            with self.assertRaises(ValueError):
                corpus.fetch_pubmed(['1'])

    def test_paper_retrieval_respects_indra_batch_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            data = self.prepare(Path(temp))
            with closing(sqlite3.connect(data / 'dataset.sqlite')) as db, db:
                db.executemany("INSERT INTO papers VALUES (?,NULL,NULL,'pending')",
                               [(str(i),) for i in range(1, 402)])
            with patch.object(corpus, 'fetch_pubmed', return_value={}) as fetch, patch('time.sleep'):
                corpus.papers(data, fetch=True)
            batches = [call.args[0] for call in fetch.call_args_list]
            self.assertEqual([len(batch) for batch in batches], [200, 200, 1])
            self.assertEqual({pmid for batch in batches for pmid in batch},
                             {str(i) for i in range(1, 402)})

    @unittest.skipUnless(importlib.util.find_spec('indra'),'INDRA import dependency not installed')
    def test_pickle_stream_preserves_shared_objects_grounding_and_context(self):
        from indra.statements import Agent,Activation,Evidence
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            ev=Evidence(text='A activates B.',pmid='1',annotations={'array':np.array([1,2]),'score':np.float64(.5)})
            # NumPy arrays are deliberately not allowed by the restricted pickle loader.
            ev.annotations={'score':np.float64(.5)}
            a=Agent('A',db_refs={'HGNC':'1'});b=Agent('B',db_refs={'HGNC':'2'})
            s=Activation(a,b,evidence=[ev,ev]);s2=Activation(b,a,evidence=[ev]);s.supports=[s2]
            source=root/'source.pkl';source.write_bytes(pickle.dumps([s,s2],protocol=4))
            actual=[];corpus.read_pickle(source,lambda stmt,i:actual.append(stmt.to_json()))
            self.assertEqual(actual,[s.to_json(),s2.to_json()])
            corpus.prepare(source,root/'data')
            with closing(corpus.connect(root/'data/dataset.sqlite',True)) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM evidence').fetchone()[0],3)
                payload=json.loads(db.execute('SELECT payload FROM evidence LIMIT 1').fetchone()[0])
                self.assertEqual(payload['annotations']['score'],.5)

if __name__=='__main__':unittest.main()
