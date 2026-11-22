import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from agents.orchestrator import AgenticPipeline, QueryDecomposition
from eval.test.run_v7_ext_retrieval import score

class RetrievalOnlyTests(unittest.TestCase):
    def test_full_question_to_evidence_path(self):
        import threading
        p=object.__new__(AgenticPipeline)
        p._cancel_event=threading.Event();p.progress_callback=None
        p.graph_lane=True;p.intent_walk=True;p.causal_hints=False;p.graph_context=True
        p.chunk_probe=True;p.probe_children=True;p.seed_trim=True
        calls=[]
        p.decompose=Mock(side_effect=lambda q,**kw: (
            calls.append(('decompose',q)) or QueryDecomposition(
                todos=['retrieval question'],causal_directions=['none'])))
        batch=object();graph=object()
        p.graph_agent=Mock()
        p.graph_agent.prepare_batch.side_effect=lambda todos,**kw: (
            calls.append(('prepare_graph',todos)) or batch)
        p.graph_agent.retrieve_todo.side_effect=lambda b,i: (
            calls.append(('walk',b,i)) or graph)
        p._graph_payload=Mock(return_value={'walk':{'seed_ids':['seed']}})
        tr={'todo':'retrieval question','chunks':[{'id':'file','chunk_index':2}],
            'elapsed_ms':0}
        p.run_todo=Mock(side_effect=lambda todo,gr: (
            calls.append(('layer2',todo,gr)) or tr))
        p.traversed_causal_links=Mock(return_value=[])
        p.prepare_evidence=Mock(side_effect=lambda q,trs: (
            calls.append(('order_evidence',q,trs)) or (tr['chunks'],None)))
        p.generate=Mock(side_effect=AssertionError('Generator called'))
        result=p.run('original question',use_langgraph=False,stop_after='evidence')
        self.assertEqual([c[0] for c in calls],
                         ['decompose','prepare_graph','walk','layer2','order_evidence'])
        self.assertEqual(calls[0][1],'original question')
        self.assertIs(calls[2][1],batch)
        self.assertIs(calls[3][2],graph)
        self.assertEqual(result['todo_results'],[tr])
        self.assertEqual(result['evidence_chunks'],tr['chunks'])
        p.generate.assert_not_called()

    def test_no_generation(self):
        p=object.__new__(AgenticPipeline)
        import threading
        p._cancel_event=threading.Event();p.progress_callback=None
        p.graph_lane=False;p.intent_walk=True;p.causal_hints=False;p.graph_context=True
        p.decompose=Mock(return_value=QueryDecomposition(todos=['q']))
        p.run_todo=Mock(return_value={'todo':'q','chunks':[],'elapsed_ms':0})
        p.prepare_evidence=Mock(return_value=([],None))
        p.generate=Mock(side_effect=AssertionError('Generator called'))
        r=p.run('q',use_langgraph=False,stop_after='evidence')
        p.generate.assert_not_called();self.assertEqual(r['evidence_chunks'],[])
        self.assertEqual(r['decomposition']['todos'],['q'])
    def test_default_generates(self):
        p=object.__new__(AgenticPipeline)
        import threading
        p._cancel_event=threading.Event();p.progress_callback=None
        p.graph_lane=False;p.intent_walk=True;p.causal_hints=False;p.graph_context=False
        p.decompose=Mock(return_value=QueryDecomposition(todos=['q']))
        p.run_todo=Mock(return_value={'todo':'q','chunks':[],'elapsed_ms':0})
        p.generate=Mock(return_value={'answer':'a','citations':[]})
        self.assertEqual(p.run('q',use_langgraph=False)['answer'],'a')
        p.generate.assert_called_once()
    def test_context_order(self):
        p=object.__new__(AgenticPipeline);p.graph_context=True;p.l2_fair_select=True;p.store=Mock()
        chunks=[{'id':'a','chunk_index':0},{'id':'b','chunk_index':0}]
        p._best_chunks=Mock(return_value=chunks);p._excerpts=Mock(return_value=['A','B'])
        ctx=SimpleNamespace(order=[1,0],anchors=[{},{}])
        with patch('agents.orchestrator.build_reasoning_context',return_value=ctx):
            best,_=p.prepare_evidence('q',[])
        self.assertEqual([c['id'] for c in best],['b','a'])
    def test_rank_eleven_and_empty_children(self):
        cap={'retrieved_seeds':[str(i) for i in range(11)],'retrieved_children':[],
             'selected_files':[],'selected_chunks':[f'a#{i}' for i in range(11)]}
        row={'_seeds':['10'],'_children':[],'_gold_files':['a.md'],'_gold_chunks':['a#10']}
        s=score(cap,row)
        self.assertEqual(s['chunks_hit_at_10'],0)
        self.assertAlmostEqual(s['chunks_mrr'],1/11)
        self.assertIsNone(s['children_f1'])
        self.assertEqual(s['files_f1'],0)
class SessionBridgeTests(unittest.TestCase):
    def test_concurrent_requests_and_replay(self):
        import tempfile,json,time
        from pathlib import Path
        from concurrent.futures import ThreadPoolExecutor
        from eval.test.run_v7_ext_retrieval import SessionBridge
        with tempfile.TemporaryDirectory() as directory:
            bridge=SessionBridge(Path(directory)/'capture');bridge.sample='sample'
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(bridge.structured,'model','system',q,QueryDecomposition) for q in ['a','b']]
                deadline=time.monotonic()+5
                while len(list(bridge.queue.glob('*.request.json')))<2:
                    if time.monotonic()>deadline:self.fail('Requests were not queued')
                    time.sleep(.01)
                for request in bridge.queue.glob('*.request.json'):
                    q=json.loads(request.read_text())['user']
                    request.with_name(request.name.replace('.request.json','.response.json')).write_text(json.dumps({'todos':[q]}))
                self.assertEqual([f.result(timeout=5).todos for f in futures],[['a'],['b']])
            self.assertEqual(bridge.structured('model','system','a',QueryDecomposition).todos,['a'])
            self.assertEqual(len(bridge.base.with_suffix('.llm.jsonl').read_text().splitlines()),2)

if __name__=='__main__':unittest.main()


class ManifestSegmentTests(unittest.TestCase):
    """--new-segment (2026-11-09): an unfinished run continues under a
    changed pipeline; the prior manifest is kept as a frozen segment."""
    def test_segments(self):
        from eval.test.run_v7_ext_retrieval import merge_manifest, segment_of
        old={'sources':{'a':'1'},'model':'m'};new={'sources':{'a':'2'},'model':'m'}
        recs={'q1':{'error':''},'q2':{'error':''},'q3':{'error':'boom'}}
        self.assertEqual(merge_manifest(None,new,{}),[new])
        self.assertEqual(merge_manifest(old,old,recs),[old])
        with self.assertRaises(RuntimeError):merge_manifest(old,new,recs)
        segs=merge_manifest(old,new,recs,new_segment=True)
        self.assertEqual(segs,[dict(old,ids=['q1','q2']),new])
        # resuming the continued run keeps its segments; failed q3 reruns in segment 1
        self.assertEqual(merge_manifest({'segments':segs},new,recs),segs)
        self.assertEqual([segment_of(segs,i) for i in ('q1','q2','q3')],[0,0,1])
