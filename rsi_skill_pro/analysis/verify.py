"""Offline reproduction of the paired statistics and first changes. Python 3.10+, no model calls."""
from collections import Counter, defaultdict
import argparse, csv, gzip, hashlib, json, math, random, re
from pathlib import Path
from statistics import fmean
from rsi_skill_pro import ROOT
TAGS=['M1r3','M1r5','M1r6','M1r7','M2r5','M2r6']
def require(ok,reason):
    if not ok:
        raise ValueError(reason)
def H(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def records(p):
    with p.open(encoding='utf-8-sig') as f:
        for s in f:
            yield json.loads(s)
def compact(src):
    for ln in (src/'manifest.sha256').read_text().splitlines():
        expected,rel=ln.split(None,1)
        p=(src/rel).resolve()
        require(p.is_relative_to(src.resolve()) and hashlib.sha256(p.read_bytes()).hexdigest()==expected,rel)
    run=src/'run01'
    lock=json.loads((run/'locked.json').read_text())
    plan=lock['plan']
    require(H(plan)==lock['lock'],'lock')
    raw=list(records(run/'episodes.jsonl'))
    games=list(records(run/'runtime/games.jsonl'))
    require(len(raw)==len(games)==len(plan['order'])==480,'count')
    for i,(g,r,j) in enumerate(zip(games,raw,plan['order'])):
        require(r['arm']==j['arm'] and r['case_id']==j['case']['case_id'] and r['seed']==j['case']['seed'] and r['index']==i,'schedule')
        require(r['case_id'] not in plan['omitted'] and r['lock']==lock['lock'] and r['policy_hash']==H(plan['arms'][r['arm']]),'job configuration')
        require(all(g[k]==r[k] for k in ('action_hash','reward','success','steps','seed','arm','case_id','invalid')),'episode checks')
    steps=list(records(run/'runtime/steps.jsonl'))
    reqs={}
    for x in records(run/'runtime/calls.jsonl'):
        require(x['req'] not in reqs,'dup req')
        reqs[x['req']]=dict(kind=x['kind'],context=x['context'],text=x['text'],nt=len(x['ids']),no=len(x['outids']),
            prompt=x['prompt'] if x['kind'] in ('select','terminate') else None)
    require(len(reqs)==15805,'request count')
    used=set()
    compact_steps=[]
    for x in steps:
        a=x['context']['arm']
        st=dict(id=x['cid'],arm=a,j=x['context']['step'],skill=x['sid'],age=x['age'],stop=x['stop'],action=x['action'],
                invalid=x['invalid'],done=x['done'],feedback=x['feedback'],in_tok=0,out_tok=0)
        for kind,meta in [('select',x['route']),('terminate',x['termination']),('action',x)]:
            if not meta: continue
            q=meta['req']
            v=reqs[q]
            require(q not in used and v['kind']==kind and x['context']==v['context'],'request pairing')
            used.add(q)
            st['in_tok']+=v['nt']
            st['out_tok']+=v['no']
            if kind=='select':
                require(meta['raw']==v['text'].strip() and meta['picked']==x['sid'],'selection')
                st['route']=dict(req=q,choice=meta['raw'],decision=meta['decision'],prompt=v['prompt'])
            elif kind=='terminate':
                st['controller']=dict(req=q,raw=v['text'].strip(),status=meta['status'],prompt=v['prompt'])
            else:
                require(x['action']==v['text'].strip(),'action')
        compact_steps.append(st)
    require(len(used)==len(reqs),'unused requests')
    return dict(lock=lock['lock'],arms=plan['arms'],episodes=raw,steps=compact_steps)
def stats(x):
    rng=random.Random(62262)
    vals=sorted(fmean(rng.choices(x,k=len(x))) for _ in range(5000))
    return dict(mean=fmean(x),lo=vals[124],hi=vals[4874],
                w=sum(a>1e-10 for a in x),t=sum(abs(a)<=1e-10 for a in x),l=sum(a< -1e-10 for a in x))
def calc(data):
    d=defaultdict(list)
    for s in data['steps']:d[s['id'],s['arm']].append(s)
    ep={(r['case_id'],r['arm']):r for r in data['episodes']}
    cases=[c for c,a in ep if a=='B']
    require(len(ep)==len(data['episodes'])==len(d)==480 and len(cases)==32 and len(data['steps'])==7694,'sample count')
    require(len(set(cases))==32 and len(set(r['seed'] for r in ep.values()))==32 and all(r['seed']==ep[c,'B']['seed'] for (c,a),r in ep.items()),'case/seed matching')
    require(set(ep)=={(c,a) for c in cases for a in data['arms']},'incomplete cases')
    for k,r in ep.items():
        z=d[k]
        require(all(v['j']==i+1 and v['done']==(i+1==len(z)) for i,v in enumerate(z)) and len(z)==r['steps'],'step alignment')
        require(H(data['arms'][k[1]])==r['policy_hash'] and data['lock']==r['lock'],'snapshot')
        require(H([u['action'] for u in z])==r['action_hash'] and r['status']=='ok','action sequence')
        require(sum(u['in_tok'] for u in z)==r['in_tokens'] and sum(u['out_tok'] for u in z)==r['out_tokens'],'tokens')
        seen=set()
        last=None
        for s in z:
            require((s['action'] in seen)==s['invalid'],'repetition')
            seen.add(s['action'])
            if s['invalid']:continue
            m=re.search(r'Feedback: (\d+) black peg\(s\), (\d+) white peg\(s\)',s['feedback'])
            if not m:require(s['done'] and r['success']==1,'unobserved feedback')
            last=(2*int(m[1])+int(m[2]))/8 if m else 1
        require(last==r['reward'] and (last==1)==bool(r['success']),'terminal reward')
        require(z[0]['action']=='[1 2 3 4]','opening')
    out=[]
    batch={}
    changes=[]
    for t in TAGS:
        a=t+'_matched'
        b=t+'_full'
        left=[ep[c,a] for c in cases]
        right=[ep[c,b] for c in cases]
        dd=[x['reward']-y['reward'] for x,y in zip(left,right)]
        batch[t]=dict(delta=fmean(dd),wins=sum(x['success'] for x in left),baseline_wins=sum(x['success'] for x in right),
            action_changes=sum(x['action_hash']!=y['action_hash'] for x,y in zip(left,right)),
            reward_changes=sum(v!=0 for v in dd))
        for name in (a,b):
            seq=[d[c,name] for c in cases]
            batch[t][name]=dict(second_status=dict(Counter(x[1]['controller']['raw'] for x in seq)),
                first_skill_runs_eight=sum(len(x)>=8 and x[7]['age']==8 and x[0]['skill']==x[7]['skill'] for x in seq))
        for c in cases:
            x,y=d[c,a],d[c,b]
            if t not in ['M1r5','M1r6','M2r5']: continue
            for seq in (x,y):
                require(all(not s['skill'].startswith('StrategicPlanning_v1@' if t!='M1r6' else 'SelfConsistencyCheck_v1@') for s in seq),'unexpected exposure')
            j=next((i for i,(l,r) in enumerate(zip(x,y)) if l['skill']!=r['skill']),None)
            if j is None: continue
            l,r=x[j],y[j]
            require(all((v['action'],v['feedback'],v['skill'])==(w['action'],w['feedback'],w['skill']) for v,w in zip(x[:j],y[:j])),'prefix mismatch')
            lm,rm=l['route'],r['route']
            prefix='[AVAILABLE skills]'
            require(lm['prompt'].split(prefix)[0]==rm['prompt'].split(prefix)[0] and prefix in lm['prompt'],'public history')
            if t=='M2r5':
                extra=[ln for ln in lm['prompt'].splitlines(keepends=True) if ln.startswith('- StrategicPlanning_v1:')]
                require(len(extra)==1 and lm['prompt'].replace(extra[0],'')==rm['prompt'],'more than one line changed')
            changed=next((v['j'] for v,w in zip(x,y) if v['action']!=w['action']),0)
            changes.append(dict(round=t,seed=ep[c,a]['seed'],step=j+1,old_stop=r['stop'],new_stop=l['stop'],old_req=rm['req'],new_req=lm['req'],
                old=rm['choice'],new=lm['choice'],state=H(lm['prompt'].split(prefix)[0]),first_action_change=changed,
                old_reward=ep[c,b]['reward'],new_reward=ep[c,a]['reward'],reward_delta=ep[c,a]['reward']-ep[c,b]['reward'],
                success_delta=ep[c,a]['success']-ep[c,b]['success']))
    for c in cases:
        def diff(t,k):return ep[c,t+'_matched'][k]-ep[c,t+'_full'][k]
        out.append(dict(seed=ep[c,'B']['seed'],**{t:diff(t,'reward') for t in TAGS},
            primary=fmean(diff(t,'reward') for t in TAGS),success=fmean(diff(t,'success') for t in TAGS),
            evolved=ep[c,'C']['reward']-ep[c,'B']['reward'],wording=ep[c,'C']['reward']-ep[c,'C_old_steps']['reward']))
    result={k:stats([r[k] for r in out]) for k in ('primary','success','evolved','wording')}
    for arm in ['full','matched','C','B','C_old_steps']:
        a=[r for (_,u),r in ep.items() if u==arm or u.endswith('_'+arm)]
        result[arm]=dict(n=len(a),reward=fmean(r['reward'] for r in a),wins=sum(r['success'] for r in a),
            seconds=sum(r['seconds'] for r in a),tokens=sum(r['in_tokens']+r['out_tokens'] for r in a),
            invalid=sum(r['invalid'] for r in a),steps=sum(r['steps'] for r in a))
    route5=[r for r in changes if r['round']=='M2r5']
    require(len(route5)==len(set(r['state'] for r in route5))==7,'distinct route histories')
    require(all(r['step']==10 and r['old_stop']==r['new_stop']=='age' and
                r['old']=='<choice>ReActDecision</choice>' and
                r['new']=='<choice>StructuredCoT_v1</choice>' for r in route5),'switch direction')
    require(sum(bool(r['first_action_change']) for r in route5)==6 and
            {r['seed']:r['reward_delta'] for r in route5 if r['reward_delta']}=={971094:0.125,971117:0.125},'route effects')
    for a in ('M1r3_matched','M2r6_matched'):
        for c in cases:
            seq=d[c,a]
            require(seq[0]['skill'].startswith('StrategicPlanning_v1@') and seq[1]['age']==2,'opening not retained')
            if len(seq)>=8 and seq[7]['age']==8:
                require(all(s['age']==i and s['skill']==seq[0]['skill'] for i,s in enumerate(seq[:8],1)),'opening continuity')
    req=next(s['controller'] for s in data['steps'] if s.get('controller',{}).get('req')==252)
    require('Feedback: 2 black peg(s), 1 white peg(s)' in req['prompt'] and
            'Stop IF a valid move is submitted and the environment returns initial feedback' in req['prompt'] and
            req['raw']=='<status>CONTINUE</status>','controller case 252')
    result['rounds']=batch
    return result,out,changes
def csvwrite(p,arr):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(arr[0]))
        w.writeheader()
        w.writerows(arr)
def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--evaluation-archive','--original',dest='evaluation_archive',type=Path,help='Optional path to the extracted evaluation archive')
    arg.add_argument('--training-archive',type=Path,help='Optional path to the extracted training archive')
    arg.add_argument('--out',type=Path,help='Optional NEW folder for recomputed reports')
    opt=arg.parse_args()
    with gzip.open(ROOT/'data/trajectories.json.gz','rt',encoding='utf8') as f:data=json.load(f)
    if opt.evaluation_archive:require(data==compact(opt.evaluation_archive),'changed archive')
    result,items,changes=calc(data)
    from .scoring import check_groups
    check_groups(ROOT, data, opt.training_archive)
    from .clipping import compute
    clip = compute(ROOT)
    require(clip==json.loads((ROOT/'results/clip.json').read_text()),'clipping sensitivity')
    print('Final decision changes for full128 / adaptive / matched128 / matched120:',[r['changed_decision'] for r in clip])
    if opt.out:
        opt.out.mkdir(exist_ok=False,parents=True)
        (opt.out/'clip.json').write_text(json.dumps(clip,indent=2)+'\n')
        csvwrite(opt.out/'cases.csv',items)
        csvwrite(opt.out/'routing.csv',changes)
        (opt.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    else:
        require(result==json.loads((ROOT/'results/summary.json').read_text()),'result changed')
    print('32 cases, 480 episodes, 7694 moves. Primary:', result['primary'])
    print('Rounds with no changed skill executed. First router changes:',dict(Counter(r['round'] for r in changes)))
    print('Reward changed:',sum(r['reward_delta']!=0 for r in changes))
if __name__=='__main__':main()
