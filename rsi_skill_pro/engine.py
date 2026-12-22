import time,os,random,json,re,csv,sys,math,traceback
from pathlib import Path as P
from rsi_skill_pro.paired import H,save,read,table,check
from rsi_skill_pro import pilot
_clock = P('start.monotonic')
T0 = float(_clock.read_text()) if _clock.is_file() else time.monotonic()
TASK=os.getenv('TASK','FrozenLake-v0')
MODEL = os.getenv('MODEL_PATH') or os.getenv('M7')
def elapsed():return time.monotonic()-T0
def log(path,**d):
 with P(path).open('a') as f:
  print(json.dumps(dict(t=elapsed(),**d),ensure_ascii=False,allow_nan=False,default=lambda x:x.item()),file=f)
def cases(split):return [x for x in table(P(os.getenv('RESERVED','reserved.csv'))) if x['split']==split]
def boot(case):
 import textarena as ta
 env,cid,p=pilot.boot(ta,TASK,int(case['seed']))
 assert cid==case['case_id'] and H(p)==case['initial_hash']
 return env,cid,p
def action(x):
 a=x['text'].strip()
 return a if x['finish']=='stop' and re.fullmatch(pilot.TASKS[TASK][2],a,re.I) else '[]'
def build(s,text,env):return pilot.prompt(env,s,text)
class Engine:
 use_vllm=True
 def __init__(self):
  if not MODEL:
   raise ValueError('Set MODEL_PATH to the local model directory')
  assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
  from transformers import AutoTokenizer
  from vllm import LLM,SamplingParams
  self.SP=SamplingParams
  self.tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
  self.llm=LLM(model=MODEL,tensor_parallel_size=1,max_model_len=32768,max_num_seqs=16,max_num_batched_tokens=4096,
      enable_prefix_caching=False,gpu_memory_utilization=.78,seed=42,generation_config='vllm')
  print('READY',elapsed(),flush=True)
 def start(self,path,seed,train,limit):
  self.path=P(path);self.path.mkdir()
  self.train=train;self.rng=random.Random(seed);self.deadline=limit
  self.i=0;self.context={};self.usage=[0,0]
  from rsi_skill_pro.agent.audit import audit
  audit.emit=self.event
 def event(self,kind,**d):
  log(self.path/'events.jsonl',context=self.context,kind=kind,**d)
 def ids(self,p):
  return list(self.tok.apply_chat_template([dict(role='user',content=p)],tokenize=True,add_generation_prompt=True))
 def gen(self,ps,kind,cap):
  assert elapsed()<self.deadline,'time guard'
  t=time.monotonic();ids=[self.ids(p) for p in ps]
  assert all(0<len(z)<=32768-cap for z in ids)
  seeds=[self.rng.randrange(2**31) if self.train else 42 for _ in ps]
  sp=[self.SP(temperature=.6 if self.train else 0.,top_p=.9 if self.train else 1.,max_tokens=cap,seed=s,logprobs=1 if kind=='action' else None) for s in seeds]
  res=self.llm.generate([dict(prompt_token_ids=z) for z in ids],sp,use_tqdm=False)
  sec=time.monotonic()-t
  result=[]
  for p,z,s,r in zip(ps,ids,seeds,res,strict=True):
   assert z==list(r.prompt_token_ids)
   y=r.outputs[0];out=list(y.token_ids)
   lp=[float(a[b].logprob) for a,b in zip(y.logprobs,out,strict=True)] if y.logprobs else []
   self.i+=1
   row=dict(req=self.i,context=self.context.copy(),kind=kind,prompt=p,ids=z,seed=s,cap=cap,train=self.train,text=y.text,finish=y.finish_reason,outids=out,lp=lp,seconds=sec/len(ps),batch=len(ps))
   log(self.path/'calls.jsonl',**row)
   self.usage[0]+=len(z);self.usage[1]+=len(out)
   result.append(row)
  self.last=result[-1]
  return result
 def __call__(self,p):
  return self.gen([p],'update',2048)[0]['text']
 def gradients(self,ps):return [x['text'] for x in self.gen(ps,'gradient',1536)]
 def compute_logprob_batch(self,ps,actions):
  import torch
  from rsi_skill_pro.agent import probability
  assert elapsed()<self.deadline
  t=time.monotonic()
  spans=[(self.ids(p),a) for p,a in zip(ps,actions,strict=True)]
  assert all(a and len(z+a)<32768 for z,a in spans)
  res=self.llm.generate([dict(prompt_token_ids=z+a) for z,a in spans],self.SP(max_tokens=1,temperature=0.,prompt_logprobs=1),use_tqdm=False)
  vals=[probability.extract(r,z+a,len(z)) for (z,a),r in zip(spans,res,strict=True)]
  self.scores=vals
  log(self.path/'scores.jsonl',context=self.context,seconds=time.monotonic()-t,spans=[dict(prefix=H(z),n=len(z),action=a,lp=v) for (z,a),v in zip(spans,vals)])
  return torch.tensor([sum(v) for v in vals],dtype=torch.float32)
 def close(self):pilot.Local.close(self)

def init():
 from rsi_skill_pro.agent.utils.encode import init_text_encoder
 init_text_encoder(device='cpu')
 from rsi_skill_pro.agent.run import SkillMDP
 return SkillMDP.__new__(SkillMDP)
def smoke(e,path):
 from rsi_skill_pro.agent.skills.skill_pool import SkillPool
 from rsi_skill_pro.agent.audit import ident,snapshot
 from rsi_skill_pro.agent.skills.skill_evolution import SkillEvolution
 e.start(path,77111,True,2700)
 mdp=init()
 pool=SkillPool()
 assert len(pool.skills)==6
 save(e.path/'initial.json',snapshot(pool))
 ev=SkillEvolution(e)
 for case in cases('dev')[:4]:
  env,c,p=boot(case)
  for j in range(1,6):
   e.context=dict(case=c,step=j)
   sk=pool.select_skill(p,lambda s:e.gen([s],'select',1024)[0]['text'],'llm_model',0.)
   text=build(p,sk.format_for_llm() if sk else '',TASK)
   x=e.gen([text],'action',128)[0];a=action(x)
   done,_=env.step(action=a)
   _,after=env.get_observation()
   if sk:
    v=ev._compute_skill_logprobs(sk,[p],[x['outids']],[TASK],build)
    delta=max(abs(i-k) for i,k in zip(x['lp'],e.scores[0],strict=True))
    assert e.ids(text)==x['ids'] and x['outids'] and e.tok.decode(x['outids'],skip_special_tokens=True).strip()==x['text'].strip()
    log(e.path/'audit.jsonl',cid=c,step=j,sid=ident(sk),action=a,request=x['req'],generation=x['lp'],rescored=e.scores[0],delta=delta,feedback=after[len(p):])
    print('verified',j,ident(sk),a,x['outids'],delta,flush=True)
    assert delta<.15,'logprob disagreement'
    if j>1:return
   if done:break
   p=after
 raise ValueError('no real skill during multi-step verification')


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Check the local language model and initial skills.")
    parser.add_argument('output')
    args = parser.parse_args()
    engine = Engine()
    try:
        smoke(engine, args.output)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
