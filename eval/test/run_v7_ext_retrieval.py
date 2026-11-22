"""Resumable live v7-ext retrieval captures; no generation. See --help."""
from __future__ import annotations
import argparse, csv, hashlib, json, logging, os, sys, threading, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
os.environ['ONTOLOGY_GRAPH'] = 'v4'
os.environ['LLM_PROVIDERS'] = 'fau'
from dotenv import load_dotenv
load_dotenv(ROOT / '.env')
from matching import prf, file_match_scores, chunk_match_scores
from v6_data import load_v6
OUT = ROOT / 'eval/test/results'
DATA = ROOT / 'eval/eval_v7_ext.csv'
MODELS = {'session': ('gpt-6-1-sol', 'gpt-6-1-sol'),
          'oss': ('gpt-oss-120b', 'gpt-oss-120b'),
          'deepseek': ('deepseek-v4-flash-0731', 'deepseek-ai/DeepSeek-V4-Flash-0731'),
          'phi': ('phi-4-mini-instruct', 'Microsoft/Phi-4-mini-instruct'),
          'qwen': ('qwen3-8-27b', 'qwen3.8-27b'),
          'deepseek-ext': ('deepseek-v4-1-flash', 'deepseek-v4.1-flash'),
          'glm': ('glm-4-7-flash', 'z-ai/glm-4.7-flash-free')}   # label without dots: file names use with_suffix
# models served by the eval lanes, not by FAU: (lane module, lane set,
# provider label). qwen = Groq keys (qwen/qwen3.8-27b) and AcademicCloud
# (qwen3.8-27b) as peers, least usage then least busy, AcademicCloud's
# request cap kept (eval/test/lanes_v7.py). deepseek-ext (2026-11-11, user:
# the DeepSeek re-run after the FAU outage) = TokenHarbor keys on
# deepseek-v4.1-flash:free, then QwenCloud deepseek-v4.1-flash (1M-token
# quota), then NVIDIA keys as rescue; glm = ZenMux z-ai/glm-4.7-flash-free
# (eval/test/lanes_ext.py)
LANE_SETS = {'qwen': ('lanes_v7', 'qwen-peer', 'groq+academiccloud'),
             'deepseek-ext': ('lanes_ext', 'deepseek', 'tokenharbor+qwencloud+nvidia'),
             'glm': ('lanes_ext', 'glm', 'zenmux')}
# failed LLM calls (2026-11-11, after the DeepSeek run of 2026-11-10 ran 48
# of 50 items on the deterministic fallback yet recorded them as
# successful): every structured call that ends without a reply is counted
# per item (llm_calls / llm_null / llm_unavailable). A call no provider
# answered (outage, rate limit, timeout) makes the attempt fail; after
# ITEM_ATTEMPTS the item is recorded with an error, so a resume repeats it,
# and the run stops instead of going on without a model. A reply that did
# not parse is the model's own answer quality and stays in llm_null only.
ITEM_ATTEMPTS = 3
# retrieval switches of 2026-11-09 (agents/*, retrieval/layer2_retriever.py):
# their effective values are recorded in the manifest, so a run is never
# resumed under other switches; --tag keeps an arm's files apart
def effective_switches(pipe):
    import agents.graph_retriever_agent as g
    import agents.reflector_agent as r
    l2=pipe.vector_agent.layer2
    # 2026-11-11: TIER2_TRIAGE=gated (default) adds its gate rank; strict /
    # rescue keep the 2026-11-09 fingerprint, so their manifests still match
    gate={'TIER2_GATE_RANK':pipe.TIER2_GATE_RANK} if pipe.tier2_triage=='gated' else {}
    return {'TIER2_TRIAGE':pipe.tier2_triage,**gate,'L2_FILE_CHUNK_CAP':pipe.l2_file_cap,
            'PROBE_PIN_TOP':g.PROBE_PIN_TOP,'AUTHOR_FILTER_POSITIVE':g.AUTHOR_FILTER_POSITIVE,
            'ORCH_SOURCE_TODOS':pipe.source_todos,'ORCH_TODO_DEPENDENCIES':pipe.todo_dependencies,
            'L2_SUMMARY_LANE':l2.summary_lane,'L2_SUMMARY_WEIGHT':l2.summary_weight,'L2_CONTEXT_BM25':l2.bm25_collection==l2.ctx_collection,
            'L2_CONTEXT_DENSE':l2.dense_collection==l2.ctx_collection,'L2_MAXSIM_SIGMA':l2.sigma,
            'TIER2_CALLS':r.TIER2_CALLS,'TIER2_CALLS_BY_MODEL':r.TIER2_CALLS_BY_MODEL}
csv.field_size_limit(sys.maxsize)
LOCK = threading.RLock()
def dump(x): return json.dumps(x, ensure_ascii=False, default=str)
def atomic(p, x):
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(dump(x)); tmp.replace(p)
def append(p, x):
    with LOCK, p.open('a') as f: f.write(dump(x)+'\n'); f.flush(); os.fsync(f.fileno())
def unique(xs): return list(dict.fromkeys(x for x in xs if x))
def score(cap, row):
    out = {}
    for name, gold in [('seeds', row['_seeds']), ('children', row['_children'])]:
        r = cap['retrieved_'+name]
        scores = prf(r, gold)
        first = next((i for i,x in enumerate(r,1) if x in gold), None)
        scores.update(hit_at_10=float(first is not None and first<=10), mrr=1/first if first else 0.)
        for key in ['precision','recall','f1','hit_at_10','mrr']:
            out[name+'_'+key] = scores[key] if gold else None
    for name, r, g, fun in [('files',cap['selected_files'],row['_gold_files'],file_match_scores),
                             ('chunks',cap['selected_chunks'],row['_gold_chunks'],chunk_match_scores)]:
        scores = fun(r,g,k=10)
        for key in ['precision','recall','f1','mrr']: out[name+'_'+key] = scores.get(key)
        out[name+'_hit_at_10'] = scores.get('hit_rate_at_k')
    return out
class BridgeAbort(BaseException): pass
class SessionBridge:
    fast = strong = reasoning = 'gpt-6-1-sol'
    def __init__(self, base):
        self.base=base; self.queue=base.with_suffix('.queue'); self.queue.mkdir(exist_ok=True)
        self.sample=''; self.error_callback=None
    def context_window(self, model): return 32768
    def structured(self, model, system_prompt, user_prompt, response_model, **kw):
        request={'sample': self.sample, 'model':model, 'schema_name':response_model.__name__,
                 'schema':response_model.model_json_schema(), 'system':system_prompt,'user':user_prompt}
        key=hashlib.sha256(dump(request).encode()).hexdigest()
        req=self.queue/(key+'.request.json'); resp=self.queue/(key+'.response.json')
        if not req.exists(): atomic(req,request)
        while True:
            if resp.exists():
                try:
                    result=response_model.model_validate_json(resp.read_text())
                    if response_model.__name__=='ChunkScores':
                        import re
                        n=len(re.findall(r'^\[\d+\]$',user_prompt,re.M))
                        if sorted(v.chunk for v in result.verdicts)!=list(range(1,n+1)):
                            raise ValueError('Exactly one verdict per numbered chunk required')
                    if not (self.queue/(key+'.done')).exists():
                        append(self.base.with_suffix('.llm.jsonl'),{**request,'response':result.model_dump(),'request_id':key})
                        (self.queue/(key+'.done')).touch()
                    return result
                except Exception as e:
                    atomic(self.queue/(key+'.invalid.json'),{'error':str(e)})
                    resp.unlink()
            time.sleep(.2)
    def text(self,*a,**kw): raise BridgeAbort('Unexpected text/generation call')
    def text_stream(self,*a,**kw): raise BridgeAbort('Unexpected generation call')

def capture(res):
    trs=res.get('todo_results',[]); chunks=res.get('evidence_chunks',[])
    return {'retrieved_seeds':unique(s['concept_id'] for t in trs for s in t['graph']['seeds']),
            'retrieved_children':unique(c['concept_id'] for t in trs for c in t['graph']['reflected_children']),
            'selected_files':unique(c['id'] for c in chunks),
            'selected_chunks':unique(f"{c['id']}#{c['chunk_index']}" for c in chunks),
            'retrieval_decomposition':res.get('decomposition'),'selected_chunk_texts':chunks,
            'todos':res.get('todos',[])}

def write_results(base, rows, records, provenance):
    ordered=[records[r['id']] for r in rows if r['id'] in records]
    cols=unique(k for r in ordered for k in r)
    tmp=base.with_suffix('.csv.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,quoting=csv.QUOTE_ALL);w.writeheader()
        for r in ordered:w.writerow({k:dump(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})
    tmp.replace(base.with_suffix('.csv'))
    groups={}
    for r in ordered:
        for group in ['ALL','question_type:'+r['question_type'],'difficulty:'+r['difficulty'],'path:'+r['ontology_path_kind']]:
            groups.setdefault(group,[]).append(r)
    metric_keys=[a+'_'+b for a in ['seeds','children','files','chunks'] for b in ['precision','recall','f1','hit_at_10','mrr']]
    summary={g:{k:sum(r[k] for r in rs if r.get(k) is not None)/sum(r.get(k) is not None for r in rs) for k in metric_keys if any(r.get(k) is not None for r in rs)} for g,rs in groups.items()}
    atomic(base.with_suffix('.summary.json'),{'provenance':provenance,'expected':len(rows),'captured':len(ordered),'successful':sum(not r['error'] for r in ordered),'failures':sum(bool(r['error']) for r in ordered),'complete':len(ordered)==len(rows) and all(not r['error'] for r in ordered),'means':summary})

def merge_manifest(prior, provenance, records, new_segment=False):
    """The run's pipeline segments: [provenance] for a new run; the prior
    segments when the pipeline is unchanged; with new_segment, the prior
    ones with the last frozen to its finished record ids plus provenance.
    A legacy flat manifest is segment 0. Raises on a changed pipeline
    without new_segment."""
    segments=(prior['segments'] if prior and 'segments' in prior else [prior] if prior else [])
    if not segments:return [provenance]
    last={k:v for k,v in segments[-1].items() if k!='ids'}
    if last==provenance:return segments
    if not new_segment:raise RuntimeError('Run fingerprint changed; preserve prior artifacts before starting a new run (or continue it under the new pipeline with --new-segment)')
    earlier={i for seg in segments[:-1] for i in seg.get('ids',[])}
    done=[r for r in records if not records[r]['error'] and r not in earlier]
    return segments[:-1]+[dict(segments[-1],ids=done),provenance]

def segment_of(segments, rid):
    for i,seg in enumerate(segments[:-1]):
        if rid in seg.get('ids',[]):return i
    return len(segments)-1

def run(which, limit=None, tag='', new_segment=False):
    label,model=MODELS[which]; OUT.mkdir(exist_ok=True)
    base=OUT/(label+(f'-{tag}' if tag else '')+'-eval_v7_ext')
    rows=load_v6(path=DATA)
    if limit: rows=rows[:limit]
    sources=sorted((ROOT/'agents').glob('*.py'))+sorted((ROOT/'retrieval').glob('*.py'))+[Path(__file__),ROOT/'eval/test/matching.py']
    provenance={'dataset_sha256':hashlib.sha256(DATA.read_bytes()).hexdigest(),
                'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                'model':model,'provider':'session' if which=='session' else LANE_SETS[which][2] if which in LANE_SETS else 'fau','order':'reasoning_context','stop_after':'evidence'}
    records={}
    rp=base.with_suffix('.records.jsonl')
    if rp.exists():
        for l in rp.read_text().splitlines():
            r=json.loads(l);records[r['id']]=r
    import agents.llm as lm
    bridge=None
    if which=='session': bridge=SessionBridge(base);lm._api_instance=bridge
    from agents.orchestrator import AgenticPipeline
    pipe=AgenticPipeline()
    provenance['switches']=effective_switches(pipe)
    import retrieval.layer2_retriever as l2m
    sw=provenance['switches']
    if (l2m.SUMMARY_LANE and not sw['L2_SUMMARY_LANE']) or (l2m.CONTEXT_BM25 and not sw['L2_CONTEXT_BM25']) or (l2m.CONTEXT_DENSE and not sw['L2_CONTEXT_DENSE']) or (l2m.MAXSIM_NORM and not sw['L2_MAXSIM_SIGMA']):
        raise RuntimeError('Layer-2 fixes not ready (chunks_ctx phases, maxsim_sigma); finish ingestion/ingest_context_chunks.py and the calibration, or switch them off')
    # manifest: a list of pipeline segments (a legacy flat manifest is
    # segment 0). --new-segment continues a run under a changed pipeline:
    # the finished records stay with their segment, every record carries
    # its pipeline_segment, nothing of the prior manifest is overwritten
    manifest=base.with_suffix('.manifest.json')
    prior=json.loads(manifest.read_text()) if manifest.exists() else None
    segments=merge_manifest(prior,provenance,records,new_segment)
    if len(segments)>1 or (prior and 'segments' in prior):atomic(manifest,{'segments':segments})
    else:atomic(manifest,provenance)
    provenance={'segments':segments} if len(segments)>1 else provenance
    for rid,r in records.items():
        if len(segments)>1:r.setdefault('pipeline_segment',segment_of(segments,rid))
    lane_p=lanes=None
    if which in LANE_SETS:
        import importlib
        lanes=importlib.import_module(LANE_SETS[which][0])
        lane_p=lanes.make_provider(pipe.llm._mod,model,kind=LANE_SETS[which][1]);pipe.llm._api.providers.append(lane_p)
    fails={'calls':0,'null':0,'unavailable':0,'last':''}
    def count_error(e):
        with LOCK:
            if e['error'].startswith('ValidationError'):return
            fails['unavailable']+=1;fails['last']=e['error'][:300]
    pipe.llm.error_callback=count_error
    if which!='session':
        provider=lane_p.name if lane_p else 'fau'
        if not pipe.llm.register_user_model(model,provider) or not pipe.llm.apply_model(model,provider=provider,persist=False,pin=True): raise RuntimeError(f'Model unavailable on {provider}: '+model)
        original=pipe.llm.structured
        def traced(model,system_prompt,user_prompt,response_model,**kw):
            result=original(model,system_prompt,user_prompt,response_model,**kw)
            with LOCK:
                fails['calls']+=1;fails['null']+=result is None
            append(base.with_suffix('.llm.jsonl'),{'sample':current[0],'model':model,'schema_name':response_model.__name__,'system':system_prompt,'user':user_prompt,'response':result.model_dump() if result else None})
            return result
        pipe.llm.structured=traced
    snap=pipe.store.snapshot()
    if len(snap.parents)!=66 or len(snap.children)!=191:raise RuntimeError('Unexpected live graph')
    atomic(base.with_suffix('.graph.json'),{'nodes':snap.nodes,'edges':snap.edges})
    current=['']
    def progress(e):
        if e.get('type') in ('todos_created','graph_done'):
            append(base.with_suffix('.checkpoints.jsonl'),{'id':current[0],**e})
    pipe.progress_callback=progress
    for i,row in enumerate(rows,1):
        if row['id'] in records and not records[row['id']]['error']:continue
        if lane_p:lanes.wait_for_item(lane_p.router)
        current[0]=row['id']
        if bridge:bridge.sample=row['id']
        t=time.time();error='';res=None
        for attempt in range(1,ITEM_ATTEMPTS+1):
            with LOCK:fails.update(calls=0,null=0,unavailable=0,last='')
            try:
                res=pipe.run(row['question'],history=[],stop_after='evidence');error=''
                if not fails['unavailable']:break
                error=f"LLM unavailable on {fails['unavailable']} of {fails['calls']} calls: {fails['last']}"
                print(f'{label} {row["id"]} attempt {attempt}: {error}',flush=True)
            except Exception as e:
                error=f'{type(e).__name__}: {e}';traceback.print_exc()
            if attempt<ITEM_ATTEMPTS:
                time.sleep(120 if fails['unavailable'] else 10)
                if lane_p:lanes.wait_for_item(lane_p.router)
        cap=capture(res or {})
        rec={k:v for k,v in row.items() if not k.startswith('_')}
        rec.update(cap);rec.update(score(cap,row));rec.update(model=model,provider=segments[-1]['provider'],error=error,attempts=attempt,elapsed_s=round(time.time()-t,2),
                   llm_calls=fails['calls'],llm_null=fails['null'],llm_unavailable=fails['unavailable'])
        if len(segments)>1:rec['pipeline_segment']=len(segments)-1
        append(base.with_suffix('.raw.jsonl'),{'id':row['id'],'result':res,'error':error})
        if res:
            append(base.with_suffix('.ablation.jsonl'),{'id':row['id'],'question':row['question'],'decomposition':res['decomposition'],'todos':[{'todo':tr['todo'],'seed_ids':tr['graph']['walk']['seed_ids'],'causal_direction':tr['graph']['causal_direction'],'decade_filter':tr['graph']['decade_filter'],'author_filter':tr['graph']['author_filter']} for tr in res['todo_results']]})
        append(rp,rec);records[row['id']]=rec;write_results(base,rows,records,provenance)
        print(f'{label} [{i}/{len(rows)}] {row["id"]} chunks={len(cap["selected_chunks"])} error={error}',flush=True)
        if lane_p:print('lanes',dump({k:{x:v[x] for x in ('sent','ok','failed')} for k,v in lane_p.router.stats().items()}),flush=True)
        if fails['unavailable']:
            pipe.store.close()
            raise SystemExit(f'{label}: stopped at {row["id"]}: no model reply after {ITEM_ATTEMPTS} attempts ({error[:200]})')
    pipe.store.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--limit',type=int)
    p.add_argument('--tag',default='',help='output-name suffix for a switch arm, e.g. fixes')
    p.add_argument('--new-segment',action='store_true',help='continue an unfinished run under a changed pipeline as a new manifest segment')
    a=p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    run(a.model,a.limit,a.tag,a.new_segment)
