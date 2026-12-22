from rsi_skill_pro.engine import *
from collections import Counter
from copy import deepcopy
def route(e,pool,state,eps):
 from rsi_skill_pro.agent.audit import ident
 req=e.i
 sk=pool.select_skill(state,lambda p:e.gen([p],'select',1024)[0]['text'],'llm_model',eps)
 if req==e.i:
  assert eps>0.
  return sk,dict(mode='explore',picked=ident(sk))
 raw=e.last['text'].strip()
 m=re.fullmatch(r'<choice>\s*([^<>]+?)\s*</choice>',raw,re.I)
 name=m[1] if m else None
 from rsi_skill_pro.agent.skills.skill_pool import labels
 tags=[s.name for s in pool.skills] if getattr(pool,"legacy",False) else labels(pool.skills)
 hits=[s for tag,s in zip(tags,pool.skills) if name and name.casefold()==tag.casefold()]
 chosen=hits[0] if len(hits)==1 else None
 why=('invalid' if not name else 'NONE' if name.upper()=='NONE' else 'ambiguous' if len(hits)>1 else 'unknown' if not hits else 'filtered' if not sk else 'pass')
 assert (chosen if chosen and (chosen.maturity<3 or chosen.avg_gain>-.015) else None) is sk
 return sk,dict(mode='llm',req=e.i,raw=raw,parsed=name,proposed=ident(chosen),decision=why,labels=tags,picked=ident(sk),menu=[ident(s) for s in pool.skills])
def play(e,mdp,pool,case,episode,eps,base_ids,arm,iteration):
 from rsi_skill_pro.agent.audit import ident
 from rsi_skill_pro.agent.data_structures import Experience
 start=time.monotonic();before=e.usage[:];env,c,p=boot(case)
 used=[];tr=[];sk=None;age=0;invalid=0;skill_steps=0;new_steps=0
 mdp.llm_policy=lambda s:e.gen([s],'terminate',1024)[0]['text']
 for j in range(1,129):
  e.context=dict(episode=episode,step=j,iteration=iteration,arm=arm)
  route_info=None;stop=None;term=None;prior=ident(sk)
  if pool:
   if sk:
    if age>=8:stop='age'
    else:
     flag=mdp._should_terminate(p,sk)
     term=dict(req=e.i,status=mdp._parse_status_response(e.last['text']))
     if flag:stop='controller'
    if stop:sk=None;age=0
   if not sk:
    sk,route_info=route(e,pool,p,eps)
    if sk:used.append(sk)
  sid=ident(sk)
  if sk:
   skill_steps+=1;age+=1;new_steps+=int(sid not in base_ids)
  text=build(p,sk.format_for_llm() if sk else '',TASK)
  x=e.gen([text],'action',128)[0]
  a=action(x);done,info=env.step(action=a)
  bad=bool(env.state.error_count or env.state.game_info[0].get('invalid_move',False))
  invalid+=bad
  _,after=env.get_observation()
  tr.append(dict(state=p,action=a,generated_ids=x['outids'],skill_id=sid,req=e.i))
  log(e.path/'steps.jsonl',context=e.context,cid=c,previous=prior,termination=term,stop=stop,route=route_info,sid=sid,age=age,req=e.i,action=a,invalid=bad,done=bool(done),feedback=after[len(p):] if after.startswith(p) else after)
  p=after
  if done:break
 assert done,'no environment terminal'
 win=pilot.solved(TASK,env.state.game_state,a)
 rewards,infos=env.close();r=float(rewards[0]);reason=str(infos[0].get('reason',''))
 assert math.isfinite(r)
 row=dict(case_id=c,seed=int(case['seed']),arm=arm,status='ok',reward=r,success=int(win),steps=j,invalid=invalid,skill_steps=skill_steps,new_steps=new_steps,
    in_tokens=e.usage[0]-before[0],out_tokens=e.usage[1]-before[1],seconds=time.monotonic()-start,action_hash=H([t['action'] for t in tr]))
 exp=Experience(reward=r,trajectory=f"{p}.\nGame Over!\nFinal reward: {r}.\nFeedback: {reason}",
    skill=';'.join(sorted(set(o.name for o in used))) if used else 'None',env_name=TASK,transitions=tr,step_count=j)
 exp.eid=episode;exp.tid=c
 log(e.path/'games.jsonl',episode=episode,iteration=iteration,reason=reason,activated=[ident(o) for o in used],**row)
 return row,exp,used

def update(used,r,baseline):
 from rsi_skill_pro.agent.audit import ident
 counts=Counter(ident(s) for s in used)
 for name,s in {ident(o):o for o in used}.items():
  s.update_stats(reward=r,baseline=baseline,total_skill_calls_in_traj=len(used),skill_call_count_in_traj=counts[name])
