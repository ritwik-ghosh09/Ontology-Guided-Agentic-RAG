"""After the session's complete 50-item capture, run all three FAU passes."""
import argparse,json,os,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from openai import OpenAI
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'eval/test/results'
MODELS={'oss':'gpt-oss-120b','deepseek':'deepseek-ai/DeepSeek-V4-Flash-0731','phi':'Microsoft/Phi-4-mini-instruct'}
def probe(pair):
    name,model=pair;t=time.monotonic()
    try:
        with OpenAI(api_key=os.environ['OPENAI_API_KEY'],base_url='https://hub.nhr.fau.de/api/llmgw/v1',timeout=30,max_retries=0) as c:
            r=c.chat.completions.create(model=model,messages=[{'role':'user','content':'Reply with exactly {"ok":true}'}],max_tokens=64)
            text=r.choices[0].message.content or ''
            valid=json.loads(text).get('ok') is True
        return {'name':name,'model':model,'elapsed_s':time.monotonic()-t,'valid':valid}
    except Exception as e:return {'name':name,'model':model,'elapsed_s':time.monotonic()-t,'valid':False,'error':str(e)}
def main():
    load_dotenv(ROOT/'.env')
    first=OUT/'gpt-6-1-sol-eval_v7_ext.summary.json'
    while True:
        if first.exists():
            state=json.loads(first.read_text())
            if state.get('expected')==50 and state.get('captured')==50:break
        time.sleep(10)
    with ThreadPoolExecutor(max_workers=3) as ex:health=list(ex.map(probe,MODELS.items()))
    (OUT/'v7_ext_fau_latency.json').write_text(json.dumps(health,indent=2))
    for item in sorted(health,key=lambda r:(not r['valid'],r['elapsed_s'])):
        log=OUT/(item['name']+'-eval_v7_ext.run.log')
        with log.open('a') as f:
            result=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'eval/test/run_v7_ext_retrieval.py'),'--model',item['name']],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        print(item['name'],result.returncode,flush=True)
if __name__=='__main__':main()
