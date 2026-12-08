import argparse,hashlib,json,time,urllib.request
from pathlib import Path
url='http://127.0.0.1:8181/v1/chat/completions'
tests=[('conversation','Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words.',0.6,1200),('structured','Return a JSON array of 80 objects describing fictional books. Each object must have an integer id, a title, a year between 1900 and 2020, and a boolean in_print. Output only valid JSON.',0,4096),('prose','Write an essay on the Odyssey, its themes, characters, and lasting influence.',0.6,1200),('coding','Write a Python implementation of an LRU cache with O(1) get and put operations, explain the design, and include examples and tests.',0.6,1200)]
parser=argparse.ArgumentParser()
parser.add_argument('--url',default=url)
parser.add_argument('--model',default='qwen4-35b-a3b')
parser.add_argument('--output',required=True)
parser.add_argument('--settings',required=True)
args=parser.parse_args()
url=args.url
path=args.output
fixture=Path(__file__).resolve().parents[1] / 'data/bench/qwen4-source-256k.txt'
text=fixture.read_text(encoding='utf8')
digest=hashlib.sha256(text.encode()).hexdigest()
if len(text)!=256000 or digest!='5cb0460858cc4dec1cc5442c97d94ee586178089435006a1caef788e44c4c017':
 raise SystemExit('Fixture length or SHA-256 does not match')
def source_request(name,run,prompt,f,identity=False):
 body={'model':args.model,'messages':[{'role':'user','content':prompt}],'max_tokens':128,'temperature':0,'reasoning_effort':'none'}
 if identity: body['seed']=123
 req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 start=time.monotonic()
 with urllib.request.urlopen(req,timeout=600) as response: result=json.load(response)
 choice=result['choices'][0]
 row={'test':name,'run':run,'wall_s':round(time.monotonic()-start,3),'usage':result.get('usage'),'timings':result.get('timings'),'finish':choice['finish_reason']}
 if identity: row['response_sha256']=hashlib.sha256((choice['message'].get('content') or '').encode()).hexdigest()
 line=json.dumps(row);print(line,flush=True);f.write(line+'\n');f.flush()
with open(path,'x',encoding='utf8') as f:
 f.write(json.dumps({'test':'metadata','model':args.model,'settings':args.settings,'fixture_sha256':digest})+'\n')
 for i in range(3):
  source_request('source_77k',i+1,f'Long source benchmark run {i+1}. Summarize the following software source code in three brief bullet points.\n'+text,f)
 for name,prompt,temp,limit in tests:
  for i in range(3):
   body={'model':args.model,'messages':[{'role':'system','content':f'Benchmark iteration {name}-{i+1}. Follow the user request.'},{'role':'user','content':prompt}],'max_tokens':limit,'temperature':temp,'top_p':0.95,'reasoning_effort':'none','seed':123+i}
   req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
   start=time.monotonic()
   with urllib.request.urlopen(req,timeout=600) as response: r=json.load(response)
   result={'test':name,'run':i+1,'wall_s':round(time.monotonic()-start,3),'usage':r.get('usage'),'timings':r.get('timings'),'finish':r['choices'][0]['finish_reason']}
   if name=='structured':
    try: json.loads(r['choices'][0]['message'].get('content') or ''); result['valid_json']=True
    except Exception: result['valid_json']=False
   line=json.dumps(result); print(line,flush=True); f.write(line+'\n'); f.flush()

 identity='Identity check. Summarize the following software source code in three brief bullet points.\n'+text
 for i in range(2): source_request('identity',i+1,identity,f,True)
 for size in (64000,256000):
  for i in range(2):
   prompt=f'Test {size} run {i}. Summarize the following software source code in three brief bullet points.\n'+text[:size]
   source_request(f'prefill_{size}',i+1,prompt,f)
