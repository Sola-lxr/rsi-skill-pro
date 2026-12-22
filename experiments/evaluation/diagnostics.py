"""Supplementary metrics. Read only the complete outputs."""
from experiments.evaluation.compare import *
from collections import Counter
import re
from itertools import groupby
def stats(v):
 n=len(v)
 return dict(n=n,mean=fmean(v) if v else None,W=sum(x>1e-9 for x in v),T=sum(abs(x)<=1e-9 for x in v),L=sum(x< -1e-9 for x in v))
def diagnostics():
 p=P.cwd()
 sm=obj(p/'summary.json')
 assert sm['records']==480 and sm['n_cases']==32
 arms=obj(p/'locked.json')['plan']['arms']
 games={(g['case_id'],g['arm']):g for g in lines(p/'runtime/games.jsonl')}
 eps={(g['case_id'],g['arm']):g for g in lines(p/'episodes.jsonl')}
 assert len(games)==len(eps)==480
 cases=[x['case_id'] for x in rows(p/'paired_cases.csv')]
 steps=defaultdict(list)
 for s in lines(p/'runtime/steps.jsonl'):
  steps[s['cid'],s['context']['arm']].append(s)
 def clues(k):
  hist=[];repeats=consistent=0;observed=set()
  for r in steps[k]:
   z=tuple(map(int,re.findall('[1-6]',r['action'])))
   if z in observed:
    repeats+=1
    assert r['invalid']
   if r['invalid']:continue
   assert len(z)==len(set(z))==4
   m=re.search(r'Feedback: (\d+) black peg\(s\), (\d+) white peg\(s\)',r['feedback'])
   if m:fb=tuple(map(int,m.groups()))
   else:
    assert r['done'] and games[k]['success']
    fb=(4,0)
   if hist:
    def compatible(v):
     q,(b,w)=v
     return sum(i==j for i,j in zip(q,z))==b and len(set(q)&set(z))==b+w
    consistent+=int(all(compatible(v) for v in hist))
   hist.append((z,fb));observed.add(z)
  if hist:assert sum(a*b for a,b in zip(hist[-1][1],[.25,.125]))==games[k]['reward']
  initial=steps[k][0]
  opening='different'
  if not initial['invalid'] and initial['action']=='[1 2 3 4]':
   opening='0B2W' if hist[0][1]==(0,2) else 'other_feedback'
  return dict(valid=len(hist),repeat=repeats,eligible=max(0,len(hist)-1),consistent=consistent,
    opening=opening,first_action=initial['action'],first_feedback=str(hist[0][1]) if hist else '')
 facts={k:clues(k) for k in games}
 detail=[]
 for k,x in eps.items():
  detail.append(dict(index=x['index'],seed=x['seed'],case_id=k[0],arm=k[1],reward=x['reward'],success=x['success'],
    reason=games[k]['reason'],steps=x['steps'],invalid=x['invalid'],**facts[k],selected_steps=x['selected_steps'],
    hero_steps=x['hero_steps'],seconds=x['seconds'],in_tokens=x['in_tokens'],out_tokens=x['out_tokens']))
 write(p/'episode_table.csv',detail)
 def group(c,aa):
  parts={(facts[c,a]['opening'],facts[c,a]['first_feedback']) for a in aa}
  return next(iter(parts))[0] if len(parts)==1 else 'different'
 contrasts={t:(t+'_matched',t+'_full') for t in TAGS}
 main_arms=sum((list(x) for x in contrasts.values()),[])
 contrasts.update(replication=('C','B'),policy_steps=('C','C_old_steps'))
 pairs=[];metrics={};simplified=[]
 for c in cases:
  item=dict(seed=eps[c,'B']['seed'],case_id=c,opening=group(c,main_arms))
  for key,(a,b) in contrasts.items():
   left,right=steps[c,a],steps[c,b]
   u,v=eps[c,a],eps[c,b]
   first=skill=0;rec=dict(left_id='',right_id='',left_action='',right_action='',left_req='',right_req='',left_feedback='',right_feedback='',selected_left=False,selected_right=False)
   for j,(l,r) in enumerate(zip(left,right),1):
    if l['sid']!=r['sid'] and not skill:skill=j
    if l['action']==r['action']:continue
    first=j
    rec=dict(left_id=l['sid'],right_id=r['sid'],left_action=l['action'],right_action=r['action'],left_req=l['req'],right_req=r['req'],
       left_feedback=l['feedback'],right_feedback=r['feedback'],selected_left=l['sid'] in arms[a]['selected'],selected_right=r['sid'] in arms[b]['selected'])
    break
   assert bool(first)==(u['action_hash']!=v['action_hash'])
   if not first:assert u['reward']==v['reward'] and u['success']==v['success']
   if key=='policy_steps' and first:assert l['sid']==r['sid']==HERO
   delta=u['reward']-v['reward']
   dwin=u['success']-v['success']
   pairs.append(dict(case_id=c,seed=item['seed'],contrast=key,left=a,right=b,opening=group(c,[a,b]),left_reward=u['reward'],right_reward=v['reward'],delta=delta,left_success=u['success'],right_success=v['success'],success_delta=dwin,first_skill=skill,first_action=first,**rec))
   item[key]=delta;item[key+'_s']=dwin
  item['primary']=fmean(item[k] for k in TAGS)
  item['success']=fmean(item[k+'_s'] for k in TAGS)
  simplified.append(item)
 write(p/'first_divergences.csv',pairs);write(p/'by_case.csv',simplified)
 for k in ['primary','success']:
  result=paired([r[k] for r in simplified])
  assert result==sm[k]
  loo=[fmean(r[k] for r in simplified if r['case_id']!=c) for c in cases]
  metrics[k]=dict(**result,loo=[min(loo),max(loo)])
 metrics['omit_round']={t:fmean(r[k] for r in simplified for k in TAGS if k!=t) for t in TAGS}
 group_data=[]
 for key in ['primary']+list(contrasts):
  if key=='primary':a=[(r['opening'],r['primary'],r['success']) for r in simplified]
  else:a=[(r['opening'],r['delta'],r['success_delta']) for r in pairs if r['contrast']==key]
  for group_name in ['0B2W','other_feedback','different']:
   arr=[z for z in a if z[0]==group_name]
   group_data.append(dict(contrast=key,group=group_name,**stats([z[1] for z in arr]),success_delta=fmean(z[2] for z in arr) if arr else None))
 write(p/'feedback_groups.csv',group_data)
 armsums=[];skills=[]
 for a,info in arms.items():
  subset=[x for x in detail if x['arm']==a]
  counts={k:sum(x[k] for x in subset) for k in ['success','steps','valid','invalid','repeat','eligible','consistent','selected_steps','hero_steps','seconds','in_tokens','out_tokens']}
  counts['active_cases']=sum(x['selected_steps']>0 for x in subset)
  counts['target_cases']=sum(x['hero_steps']>0 for x in subset)
  counts['reward']=fmean(x['reward'] for x in subset)
  armsums.append(dict(arm=a,**counts))
  ids=[sid(s) for s in info['skills']]
  for id in sorted(set(ids)|set(info['selected'])):
   used=[s for c in cases for s in steps[c,a] if s['sid']==id]
   proposed=[s for c in cases for s in steps[c,a] if s['route'] and s['route']['proposed']==id]
   skills.append(dict(arm=a,id=id,selected=id in info['selected'],survived=id in ids,proposals=len(proposed),filtered=sum(s['route']['decision']=='filtered' for s in proposed),activations=sum(bool(s['route']) for s in used),executed=len(used),cases=len({s['cid'] for s in used})))
 write(p/'arm_totals.csv',armsums);write(p/'skill_usage.csv',skills)
 for label,aa in [('matched',[x[0] for x in list(contrasts.values())[:6]]),('full',[x[1] for x in list(contrasts.values())[:6]])]:
  sub=[x for x in detail if x['arm'] in aa]
  metrics[label]=dict(n=len(sub),reward=fmean(x['reward'] for x in sub),**{k:sum(x[k] for x in sub) for k in counts if k in sub[0] and k!='reward'})
 metrics['contrasts']={}
 for k in contrasts:
  ss=[x for x in pairs if x['contrast']==k]
  metrics['contrasts'][k]=dict(changed=sum(bool(x['first_action']) for x in ss),first_is_selected=sum(x['selected_left'] or x['selected_right'] for x in ss),both_failed_delta=sum(x['delta'] for x in ss if x['left_success']==x['right_success']==0)/len(ss),success_changes=sum(bool(x['success_delta']) for x in ss))
 save(p/'diagnostics.json',metrics)
 print('OK',len(detail),len(pairs))
if __name__=='__main__':diagnostics()
