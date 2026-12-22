"""Independent CPU audit of the extracted training archive. Only reads the archive."""
from pathlib import Path
from statistics import fmean as mean
from collections import defaultdict, Counter
import argparse, csv, hashlib, json, math, random, re


def obj(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def lines(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(p, data):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def H(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def paired(x):
    rng=random.Random(62262)
    n=len(x)
    b=sorted(mean(rng.choices(x,k=n)) for _ in range(5000))
    return dict(n=n,mean=mean(x),ci95=[b[124],b[4874]],W=sum(a>1e-9 for a in x),T=sum(abs(a)<=1e-9 for a in x),L=sum(a< -1e-9 for a in x))


def group_data(folder):
    rounds={x['iteration']:x['baseline'] for x in lines(folder/'rounds.jsonl')}
    gg=defaultdict(list)
    for z in lines(folder/'events.jsonl'):
        it=z['context']['iteration']
        if z['kind']=='candidate' and it in rounds and z['valid']:
            gg[it,z['parent_id']].append(z)
    for (it,p),cs in gg.items():
        assert len(cs)==3 and [c['candidate_index'] for c in cs]==[0,1,2]
        v=cs[0]['validation']
        ep=Counter(z['episode_id'] for z in v)
        assert len(ep)==6
        ids=lambda c:[(z['episode_id'],z['step_id'],z['req'],z['skill_id'],z['state'],z['action'],z['advantage'],z['old_logprob']) for z in c['validation']]
        mask=[j for j,z in enumerate(v) if z['skill_id']==p]
        assert all(z['match']==(z['skill_id']==p) for z in v) and mask
        assert all(ids(c)==ids(cs[0]) for c in cs)
        values=[]
        for c in cs:
            values.append([])
            for z in c['validation']:
                adv=(z['reward']-rounds[it])/ep[z['episode_id']]
                assert abs(adv-z['advantage'])<1e-8
                ratio=math.exp(min(10,max(-10,z['new_logprob']-z['old_logprob'])))
                val=min(ratio*adv,min(1.2,max(.8,ratio))*adv)
                assert math.isclose(val,z['objective'],abs_tol=2e-7,rel_tol=5e-6)
                values[-1].append(val)
            assert math.isclose(mean(values[-1]),c['j_score'],abs_tol=2e-6,rel_tol=5e-6)
        def rate(idx):
            return [mean(vals[j] for j in idx) for vals in values]
        full=rate(range(len(v)))
        on=rate(mask)
        a,b=map(lambda x:x.index(max(x)),(full,on))
        assert cs[a]['best'] and (full[a]>0)==cs[a]['accepted']
        assert b==max(range(3),key=lambda k:mean(cs[k]['validation'][j]['objective'] for j in mask))
        # Parent scored as its own candidate has ratio 1 on every retained step.
        own=mean(v[j]['advantage'] for j in mask)
        assert math.isclose(mean(z['advantage'] for z in v),cs[0]['self_j'],abs_tol=1e-7)
        before,after=full[a]>0,on[b]>0
        loo=[max(rate([j for j in mask if v[j]['episode_id']!=eid]))>0 for eid in ep]
        effect=('add' if after else 'drop') if after!=before else ('switch' if after and a!=b else 'same')
        yield dict(folder=folder.name,iteration=it,parent=p,n=len(v),matched=len(mask),unique_states=len({v[j]['state'] for j in mask}),
                   unique_state_action=len({(v[j]['state'],v[j]['action']) for j in mask}),
                   step1=sum(v[j]['step_id']==1 for j in mask),full_winner=cs[a]['skill_id'],matched_winner=cs[b]['skill_id'],
                   rank_change=int(a!=b),gate_change=int(before!=after),decision=effect,full_accept=int(before),
                   matched_accept=int(after),parent_pass=int(own>0),full_J=full[a],matched_J=on[b],matched_parent_J=own,
                   full_parent_J=mean(z['advantage'] for z in v),matched_margin=on[b]-sorted(on)[-2],
                   n_positive_matched=sum(x>0 for x in on),positive_loo_of_6=sum(loo))


def per_task(root,task,locks):
    out={}
    for k in ('1','2'):
        folder=root/('eval'+task+k)
        lock=obj(folder/'locked.json')
        assert lock.pop('lock_id')==H(lock)==locks[folder.name]
        eps=rows(folder/'episodes.csv')
        assert len(eps)==len(lock['order'])
        assert all(H(obj(folder/(a+'.json')))==v for a,v in lock['design']['policies'].items())
        games={(r['case_id'],r['arm']):r for r in lines(folder/'games.jsonl')}
        steps=defaultdict(list)
        for st in lines(folder/'steps.jsonl'):
            steps[st['cid'],st['context']['arm']].append(st)
        assert len(games)==len(steps)==len(eps)
        for r,q in zip(eps,lock['order']):
            assert all(r[u]==str(v) for u,v in q.items()) and r['lock_id']==locks[folder.name] and r['status']=='ok'
            c,a=r['case_id'],r['arm']
            seq=steps[c,a]
            assert seq[-1]['done'] and len(seq)==int(r['steps']) and H([s['action'] for s in seq])==r['action_hash']
            assert float(r['reward'])==games[c,a]['reward'] and int(r['success'])==games[c,a]['success']
            rec=out.setdefault(c,dict(task=task,seed=r['seed'],case_id=c))
            if task=='M':
                hist=[]
                for s in seq:
                    if s['invalid']:
                        continue
                    guess=tuple(int(z) for z in re.findall('[1-6]',s['action']))
                    m=re.search(r'Feedback: (\d+) black peg\(s\), (\d+) white peg\(s\)',s['feedback'])
                    if not m:
                        assert s['done'] and int(r['success'])
                    fb=tuple(map(int,m.groups())) if m else (4,0)
                    hist.append((guess,fb))
                assert (hist[-1][1][0]+hist[-1][1][1]*.5)/4==float(r['reward'])
                assert hist[0][0]==(1,2,3,4)
                g,f=hist[0]
                assert rec.setdefault('opening',str(f))==str(f)
                if a=='C':
                    y=hist[1][0]
                    black=sum(i==j for i,j in zip(g,y))
                    rec['second_'+k]=''.join(map(str,y))
                    rec['consistent_'+k]=int((black,len(set(g)&set(y))-black)==f)
            if a=='B' and k=='2':
                assert rec['B_actions']==r['action_hash'] and rec['B']==float(r['reward']) and rec['B_win']==int(r['success'])
            if a=='B':
                rec['B_actions']=r['action_hash']
            if a in 'ABC':
                key=a+k if a=='C' else a
                rec[key]=float(r['reward'])
                rec[key+'_win']=int(r['success'])
                rec[key+'_new_steps']=int(r['new_steps'])
    for rec in out.values():
        del rec['B_actions']
        for k in ('1','2'):
            rec['delta_'+k]=rec['C'+k]-rec['B']
        rec['mean_delta']=(rec['delta_1']+rec['delta_2'])/2
    return sorted(out.values(),key=lambda x:x['seed'])


def audit(root,dest):
    assert __debug__,'Run without -O'
    digest=(root/'manifest.sha256').read_text().splitlines()
    for ln in digest:
        h,f=ln.split(None,1)
        p=(root/f).resolve()
        assert p.is_relative_to(root.resolve()) and hashlib.sha256(p.read_bytes()).hexdigest()==h
    assert len(digest)==523
    dest.mkdir(exist_ok=False, parents=True)
    report={'files_verified':len(digest)}
    locks=dict(line.split() for line in (root/'pretest_locks.txt').read_text().splitlines())
    for t in ('M','F'):
        test=per_task(root,t,locks)
        groups=[g for k in '12' for g in group_data(root/('train'+t+k))]
        task_dir = dest / ('mastermind' if t == 'M' else 'frozenlake')
        task_dir.mkdir()
        write(task_dir/'groups.csv',groups)
        write(task_dir/'paired.csv',test)
        changes=[g for g in groups if g['gate_change']]
        report[t]=dict(n_groups=len(groups),rank_changes=sum(g['rank_change'] for g in groups),
                       switch_but_reject_both=sum(g['rank_change'] and not g['full_accept'] and not g['matched_accept'] for g in groups),
                       changed_gate=len(changes),decision=Counter(g['decision'] for g in groups),
                       matched_parent_agreement=sum(g['matched_accept']==g['parent_pass'] for g in groups),
                       changes_parent_also_positive=sum(g['parent_pass'] for g in changes),new_all_positive=sum(g['n_positive_matched']==3 for g in changes),
                       single_public_pair_among_changes=sum(g['unique_state_action']==1 for g in changes),
                       seed1=paired([x['delta_1'] for x in test]),seed2=paired([x['delta_2'] for x in test]),
                       combined=paired([x['mean_delta'] for x in test]),shared_wins=sum(min(x['delta_1'],x['delta_2'])>1e-9 for x in test),
                       arms={a:dict(reward=mean(x[a] for x in test),solved=sum(x[a+'_win'] for x in test),
                                    cases_using_new=sum(x[a+'_new_steps']>0 for x in test)) for a in ['A','B','C1','C2']})
        if t=='M':
            write(task_dir/'changes.csv',[g for g in groups if g['decision']!='same'])
            for label,fn in [('zero_black',lambda s:s.startswith('(0,')),('has_black',lambda s:not s.startswith('(0,')),('zero_two',lambda s:s=='(0, 2)')]:
                ss=[x for x in test if fn(x['opening'])]
                report['M'][label]=dict(n=len(ss),consistent2=sum(x['consistent_1'] for x in ss),total_delta=sum(x['delta_1'] for x in ss))
    (dest/'training_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('training_archive',type=Path)
    a.add_argument('new_output',type=Path)
    x=a.parse_args()
    audit(x.training_archive,x.new_output)
