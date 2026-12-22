from experiments.training.design import *
from collections import defaultdict,deque
def verify(f):
 lock=read(f/'locked.json')
 lid=lock.pop('lock_id')
 assert (f.name+' '+lid) in P('pretest_locks.txt').read_text().splitlines()
 assert H(lock)==lid and lock==paired.schedule(read(f/'design.json'),table(f/'cases.csv'))
 assert lock['design']['protocol']==H(protocol()) and sources()==read(f/'code.json')
 assert lock['design']['initial_hashes']==H(read(f/'init_hashes.json'))
 return lid,lock
def load(f,a):
 from rsi_skill_pro.agent.data_structures import Skill
 from rsi_skill_pro.agent.skills.skill_pool import SkillPool
 from rsi_skill_pro.legacy_pool import SkillPool as Old
 from rsi_skill_pro.agent.audit import snapshot
 obj=read(f/(a+'.json'))
 if not obj['skills']:
  assert a=='A'
  return None,H(dict(**protocol(),skills=[],menu='stable_duplicates'))
 cls=Old if a=='D' else SkillPool;pool=cls.__new__(cls)
 pool.legacy=a=='D'
 pool.skills=[Skill(**x) for x in obj['skills']]
 return pool,H(dict(**protocol(),skills=snapshot(pool),menu='literal' if pool.legacy else 'stable_duplicates'))
class Online(Engine):
 shared=None
 def gen(self,ps,kind,cap):
  if self.shared is None:return super().gen(ps,kind,cap)
  assert len(ps)==1
  old=self.shared.popleft()
  assert old['ids']==self.ids(ps[0]) and old['prompt']==ps[0] and old['kind']==kind and old['cap']==cap and not old['train']
  self.i+=1
  self.usage[0]+=len(old['ids']);self.usage[1]+=len(old['outids'])
  self.last=dict(old,context=self.context.copy(),req=self.i,source_req=old['req'],source_seconds=old['seconds'],seconds=0.,shared=True)
  del self.last['t']
  log(self.path/'calls.jsonl',**self.last)
  return [self.last]
def evaluate(e,f):
 from rsi_skill_pro.agent.audit import ident,snapshot
 from rsi_skill_pro.agent.run import SkillMDP
 mdp=SkillMDP.__new__(SkillMDP)
 lid,lock=verify(f);d=lock['design']
 init_hashes=read(f/'init_hashes.json')
 common=d['shared_B_from'];cache=defaultdict(deque)
 if common:
  other=P(common)
  lid2,lock2=verify(other)
  assert lock2['design']['policies']['B']==d['policies']['B']
  assert len(table(other/'episodes.csv'))==len(lock2['order'])
  for line in open(other/'calls.jsonl'):
   r=json.loads(line)
   if r['context']['arm']=='B':cache[r['context']['episode']].append(r)
 base={ident(o) for o in load(f,'B')[0].skills}
 e.start(f/'runtime',42,False,4450)
 e.path=f
 (f/'failed_requests.jsonl').touch()
 with (f/'episodes.csv').open('x') as out:
  w=csv.DictWriter(out,fieldnames='lock_id case_id seed arm policy_hash status reward success steps invalid skill_steps new_steps in_tokens out_tokens seconds action_hash'.split())
  w.writeheader();out.flush()
  for i,job in enumerate(lock['order']):
   before=time.monotonic()
   try:
    a=job['arm'];ep=job['case_id']+'-'+a
    pool,h=load(f,a)
    assert h==job['policy_hash']==d['policies'][a]
    initial=snapshot(pool) if pool else []
    e.shared=cache[ep] if a=='B' and common else None
    row,_,_=play(e,mdp,pool,dict(**job,initial_hash=init_hashes[job['case_id']]),ep,0.,base,a,0)
    assert not e.shared and (not pool or snapshot(pool)==initial)
    assert row['case_id']==job['case_id'] and str(row['seed'])==job['seed']
    w.writerow(dict(lock_id=lid,policy_hash=h,**row));out.flush()
    print(f.name,i+1,len(lock['order']),round(elapsed(),1),flush=True)
   except Exception:
    log(f/'failed_requests.jsonl',job=job,seconds=time.monotonic()-before,trace=traceback.format_exc())
    raise
 assert not any(cache.values())
 verify(f)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate skill libraries using a saved design.")
    parser.add_argument('folders', nargs='+', type=P)
    args = parser.parse_args()
    for folder in args.folders:
        verify(folder)
    e = Online()
    try:
        for folder in args.folders:
            evaluate(e, folder)
    finally:
        e.close()


if __name__ == "__main__":
    main()
