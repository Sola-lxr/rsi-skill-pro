"""Development only. Fixed cases. No search over actions or feedback."""
from experiments.training.evaluate import *
from collections import Counter
def rows(path):
 for l in open(path):yield json.loads(l)
def numerical(e,base):
 # Matched state and action with largest absolute historical mismatch plus median.
 from rsi_skill_pro.agent import probability
 data=sorted(table(base/'online_vs_replay.csv'),key=lambda x:abs(float(x['error'])))
 if not data:return
 calls={x['req']:x for x in rows(base/'calls.jsonl')}
 picked=[data[-1],data[len(data)//2]]
 inputs=[]
 for x in picked:
  r=calls[int(x['request'])]
  assert e.ids(r['prompt'])==r['ids']
  inputs.append((r['ids'],r['outids']))
 for x,(z,a) in zip(picked,inputs):
  t=time.monotonic()
  single=e.llm.generate([dict(prompt_token_ids=z+a)],e.SP(max_tokens=1,temperature=0.,prompt_logprobs=1),use_tqdm=False)[0]
  lp=probability.extract(single,z+a,len(z))
  # Each forced prefix is scored before teacher forcing the next token.
  forced=[]
  for i,tok in enumerate(a):
   p=z+a[:i]
   res=e.llm.generate([dict(prompt_token_ids=p)],e.SP(max_tokens=1,temperature=0.,logprobs=20),use_tqdm=False)[0]
   assert list(res.prompt_token_ids)==p
   logits=res.outputs[0].logprobs[0]
   forced.append(float(logits[tok].logprob) if tok in logits else None)
  log(e.path/'numeric.jsonl',base=str(base),row=x,single=lp,forced=forced,online=calls[int(x['request'])]['lp'],seconds=time.monotonic()-t,
   in_tokens=len(z+a)+sum(len(z)+i for i in range(len(a))),out_tokens=1+len(a))
def getpool(skills,legacy=False):
 from rsi_skill_pro.agent.data_structures import Skill
 from rsi_skill_pro.agent.skills.skill_pool import SkillPool
 from rsi_skill_pro.legacy_pool import SkillPool as Old
 cls=Old if legacy else SkillPool
 pool=cls.__new__(cls);pool.skills=[Skill(**d) for d in skills];pool.legacy=legacy
 return pool
def probe(e,out,src,n):
 from rsi_skill_pro.agent.data_structures import Skill
 from rsi_skill_pro.agent.audit import ident
 e.start(out,42,False,2880)
 for b in src:numerical(e,b)
 # Earliest accepted survivor of each run, else first valid best candidate.
 groups=[]
 for b in src:
  ev=[x for x in rows(b/'events.jsonl') if x['kind']=='candidate' and x['valid'] and x['best']]
  final={ident(s) for s in getpool(read(b/'C.json')).skills}
  groups.append(next((x for x in ev if x['skill_id'] in final),ev[0] if ev else None))
 pool=getpool(read(src[0]/'B.json'))
 old=read(P('train1/C.json')) if TASK.startswith('Frozen') else None
 for i,d in enumerate(cases('dev')[:n]):
  env,c,state=boot(d)
  from rsi_skill_pro.agent.run import SkillMDP
  mdp=SkillMDP.__new__(SkillMDP)
  game,ex,_=play(e,mdp,pool,d,c+'-B',0.,{ident(s) for s in pool.skills},'B',0)
  first=ex.transitions[0]['action']
  route0=ex.transitions[0]['skill_id']
  done,_=env.step(action=first)
  if not done:_,state=env.get_observation()
  else:env,c,state=boot(d)
  e.context=dict(case=c,mode='replay')
  output=dict(case=c,source=str(src[i%len(src)]),initial=first,step=1 if done else 2,initial_route=route0,public_hash=H(state))
  pair=groups[i%len(groups)]
  if pair:
   output["baseline_sid"]=ex.transitions[0 if done else 1]["skill_id"]
   for key,label in [('parent','parent'),('skill','child')]:
    sk=Skill(**pair[key])
    xx=e.gen([build(state,sk.format_for_llm(),TASK)],'action',128)[0]
    output[label]=dict(sid=ident(sk),action=action(xx),req=xx['req'],lp=xx['lp'])
  if old:
   for legacy,label in [(True,'old'),(False,'fixed')]:
    opt,rt=route(e,getpool(old,legacy),state,0)
    y=e.gen([build(state,opt.format_for_llm() if opt else '',TASK)],'action',128)[0]
    output[label]=dict(route=rt,action=action(y),req=y['req'])
  log(e.path/'replay.jsonl',**output)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Probe output probabilities for fixed inputs.")
    parser.add_argument('output')
    parser.add_argument('count', type=int)
    parser.add_argument('folders', nargs='+', type=P)
    args = parser.parse_args()
    e = Online()
    try:
        probe(e, args.output, args.folders, args.count)
    finally:
        e.close()


if __name__ == "__main__":
    main()
