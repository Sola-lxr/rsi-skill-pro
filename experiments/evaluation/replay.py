"""Only after the complete locked run. Independently reconstruct each public input and replay TextArena."""
from experiments.evaluation.compare import *
from collections import Counter
import re
import textarena as ta
from rsi_skill_pro import pilot
from transformers import AutoTokenizer
from rsi_skill_pro.agent.data_structures import Skill
from rsi_skill_pro.agent.audit import ident,snapshot
from rsi_skill_pro.agent.run import SkillMDP
from rsi_skill_pro.agent.skills.skill_pool import labels
from rsi_skill_pro import rollout
from rsi_skill_pro.engine import build,action
from itertools import zip_longest

def main():
 root=P.cwd()
 src=P(os.environ['SRC'])
 lock=obj(root/'locked.json')
 plan=lock['plan']
 validate_lock(root, lock)
 assert len(plan['order'])==480==obj(root/'summary.json')['records']
 assert len(plan['omitted'])==248 and set(plan['omitted'])=={x['case_id'] for x in rows(src/'reserved_mm.csv')}
 assert plan['arms']['C']['skills']==plan['arms']['C_old_steps']['skills']
 validate_inputs(src)
 fixed={sid(s):s for s in plan['arms']['C']['skills']}
 hero=Skill(**fixed[HERO]);alternate=copy.deepcopy(hero)
 alternate.policy=fixed[PARENT]['policy']
 render=obj(root/'render_check.json')
 assert render==dict(original=hero.format_for_llm(),substitution=alternate.format_for_llm())
 assert alternate.format_for_llm()!=hero.format_for_llm()
 tok=AutoTokenizer.from_pretrained((os.getenv('MODEL_PATH') or os.environ['M7']),local_files_only=True)
 mdp=SkillMDP.__new__(SkillMDP)
 calls=iter(lines(root/'runtime/calls.jsonl'));steps=iter(lines(root/'runtime/steps.jsonl'))
 usage=defaultdict(Counter);decisions=defaultdict(Counter);allcalls=0
 changed=control=nt=0;verified=[]
 base={sid(s) for s in plan['arms']['B']['skills']}
 cached={}
 for i,(job,record,game) in enumerate(zip(plan['order'],lines(root/'episodes.jsonl'),lines(root/'runtime/games.jsonl'),strict=True)):
  arm=job['arm'];case=job['case'];pol=plan['arms'][arm]
  assert record['index']==i and record['lock']==lock['lock'] and record['policy_hash']==H(pol)
  assert all(game[k]==v for k,v in record.items() if k in game)
  assert game['arm']==arm and game['seed']==case['seed']
  pool=make_pool(pol['skills'])
  env,c,p=pilot.boot(ta,TASK,case['seed'])
  assert H(p)==case['initial_hash'] and c==record['case_id']==case['case_id'] and c not in plan['omitted']
  episode=c+'-'+arm
  assert game['episode']==episode
  actions=[];active=[];selected=[];age=0;sk=None
  cnt=Counter();done=False
  def request(text,kind):
   nonlocal allcalls
   r=next(calls);allcalls+=1
   assert r['req']==allcalls and r['kind']==kind and r['context']==ctx and not r['train'] and r['seed']==42
   assert r['prompt']==text and c not in text and str(case['seed']) not in text
   assert r['cap']==(128 if kind=='action' else 1024)
   if text not in cached:
    if len(cached)>5000:cached.clear()
    cached[text]=list(tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True))
   assert cached[text]==r['ids'] and tok.decode(r['outids'],skip_special_tokens=True).strip()==r['text'].strip()
   cnt.update(in_tokens=len(r['ids']),out_tokens=len(r['outids']))
   usage[arm,kind].update(calls=1,in_tokens=len(r['ids']),out_tokens=len(r['outids']),seconds=r['seconds'],length=int(r['finish']=='length'))
   return r
  for j in range(1,record['steps']+1):
   assert not done
   ctx=dict(episode=episode,iteration=0,step=j,arm=arm)
   s=next(steps)
   assert ctx==s['context'] and s['previous']==ident(sk) and s['cid']==c
   stop=None
   if sk is not None:
    if age>=8:stop='age'
    else:
     def term(t):
      z=request(t,'terminate')
      assert s['termination']==dict(req=z['req'],status=mdp._parse_status_response(z['text']))
      return z['text']
     mdp.llm_policy=term
     if mdp._should_terminate(p,sk):stop='controller'
    if stop:age=0;sk=None
   assert stop==s['stop']
   if sk is None:
    rt=s['route']
    def route(t):
     z=request(t,'select')
     assert z['req']==rt['req'] and rt['raw']==z['text'].strip()
     assert rt['labels']==labels(pool.skills) and rt['menu']==[ident(o) for o in pool.skills]
     return z['text']
    sk=pool.select_skill(p,route,'llm_model',0.)
    assert ident(sk)==rt['picked']
    decisions[arm][rt['decision']]+=1
    if sk:active.append(ident(sk))
   else:assert not s['route']
   uid=ident(sk)
   if uid:
    age+=1
    cnt['skill_steps']+=1
    cnt['new_steps']+=int(uid not in base)
   assert age==s['age'] and uid==s['sid']
   if uid==HERO:cnt['hero_steps']+=1
   if uid in pol['selected']:selected.append(uid)
   body=sk.format_for_llm() if sk else ''
   if arm=='C_old_steps' and uid==HERO:
    assert body==render['original']
    body=alternate.format_for_llm();changed+=1
   if arm=='C' and uid==HERO:control+=1
   z=request(build(p,body,TASK),'action');a=action(z)
   assert s['req']==z['req'] and s['action']==a
   actions.append(a)
   done,_=env.step(action=a)
   bad=bool(env.state.error_count or env.state.game_info[0].get('invalid_move',False))
   assert s['done']==done and s['invalid']==bad
   cnt['invalid']+=bad
   _,after=env.get_observation()
   assert s['feedback']==(after[len(p):] if after.startswith(p) else after)
   p=after
  assert done and H(actions)==game['action_hash'] and active==game['activated']
  won=pilot.solved(TASK,env.state.game_state,a)
  rewards,info=env.close()
  assert record['success']==won and record['reward']==rewards[0] and game['reason']==info[0]['reason']
  assert all(cnt[k]==record[k] for k in ('in_tokens','out_tokens','invalid','new_steps','skill_steps','hero_steps'))
  assert snapshot(pool)==pol['skills'] and sorted(set(selected))==record['selected_executed'] and len(selected)==record['selected_steps']
  assert record['selected_survived']==sorted({ident(o) for o in pool.skills}.intersection(pol['selected']))
  nt+=len(actions)
  verified.append(dict(index=i,arm=arm,case_id=c,steps=len(actions),last_request=allcalls,verified=1))
  if i%60==59:print('Verified',i+1,flush=True)
 assert next(steps,None) is None and next(calls,None) is None
 write(root/'verified.csv',verified)
 write(root/'cost.csv',[dict(arm=k,kind=t,**v) for (k,t),v in sorted(usage.items())])
 save(root/'verification.json',dict(episodes=len(verified),calls=allcalls,actions=nt,original_target_actions=control,replaced_target_actions=changed,route_decisions=decisions,lock=lock['lock'],status='PASS'))
if __name__=='__main__':main()
