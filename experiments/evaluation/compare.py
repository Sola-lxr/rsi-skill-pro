"""Compare frozen skill libraries. Use a new run directory for model inference."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path as P
from statistics import fmean
from unittest.mock import patch
from experiments.evaluation.rescore import H, paired, obj, rows, lines, write

from rsi_skill_pro import ROOT
from rsi_skill_pro.provenance import source_hashes
TASK='Mastermind-v0'
HERO='ReActDecision_v1@1:8cbc37de952af1f7'
PARENT='ReActDecision@0:ece3765cf7900f3e'
TAGS=['M1r3','M1r5','M1r6','M1r7','M2r5','M2r6']


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def save(p,x):
    with p.open('x',encoding='utf-8') as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def sid(s):
    a=[s[k] for k in ['name','version','initiation','policy','termination']]
    return s['name']+'@'+str(s['version'])+':'+hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()[:16]


def decisions(src):
    # One simultaneous intervention per source round; do not propagate changes through later rounds.
    deltas=rows(ROOT/'data/mastermind/groups.csv')
    out={}
    for d in ['trainM1','trainM2']:
        pre={}
        ev=defaultdict(dict)
        for e in lines(src/d/'events.jsonl'):
            it=e['context']['iteration']
            if e['kind']=='pre':
                pre[it]=e['skills']
            if e['kind']=='candidate' and e['valid']:
                ev[it][e['skill_id']]=e
        rounds={z['iteration']:z for z in lines(src/d/'rounds.jsonl')}
        gs=defaultdict(list)
        for z in deltas:
            if z['folder']==d:
                gs[int(z['iteration'])].append(z)
        for it,g in gs.items():
            if all(z['decision']=='same' for z in g):
                continue
            tag=d[-2:]+'r'+str(it)
            out[tag]={}
            for mode in ('full','matched'):
                pool=copy.deepcopy(pre[it])
                selected=[]
                for row in g:
                    candidate=ev[it][row[mode+'_winner']]
                    check(candidate['parent_id']==row['parent'] and sid(candidate['skill'])==candidate['skill_id'],'candidate identity')
                    if mode=='full':
                        check(candidate['best'] and candidate['accepted']==bool(int(row['full_accept'])),'original gate')
                    if not int(row[mode+'_accept']):
                        continue
                    parent=[p for p in pool if sid(p)==row['parent']]
                    check(len(parent)==1,'missing or repeated parent')
                    parent[0]['last_evolved_iter']=it
                    new=copy.deepcopy(candidate['skill'])
                    new['maturity']=0
                    check(sid(new) not in {sid(s) for s in pool},'duplicate identical skill')
                    pool.append(new)
                    selected.append(sid(new))
                if mode=='full':
                    check(pool==rounds[it]['added'],'original pre-maintenance mismatch '+tag)
                out[tag][mode]=dict(selected=selected,pre_maintenance=pool)
    check(sorted(out)==TAGS,'unexpected disputed rounds')
    return out


def make_pool(skills):
    from rsi_skill_pro.agent.skills.skill_pool import SkillPool
    from rsi_skill_pro.agent.data_structures import Skill
    p=SkillPool.__new__(SkillPool)
    p.max_size=10
    p.skills=[Skill(**copy.deepcopy(d)) for d in skills]
    p._skill_embs={}
    return p


def policies(src):
    from rsi_skill_pro.agent.audit import snapshot
    from rsi_skill_pro.agent.utils.encode import init_text_encoder
    init_text_encoder(device='cpu')
    versions={}
    for tag,arms in decisions(src).items():
        for m,arm in arms.items():
            pool=make_pool(arm['pre_maintenance'])
            for s in pool.skills:
                pool._update_emb_cache(s)
            check(all(x is not None for x in pool._skill_embs.values()) and len(pool._skill_embs)==len(pool.skills),'missing embeddings')
            removed=pool.maintain()
            post=snapshot(pool)
            if m=='full':
                check(post==obj(src/('train'+tag[:2])/('round'+tag[-1]+'.json')),'original maintenance mismatch '+tag)
            versions[tag+'_'+m]=dict(skills=post,selected=arm['selected'],removed=removed,replace=False)
    for name,arm in [('B','B'),('C','C'),('C_old_steps','C')]:
        snap=obj(src/'evalM1'/(arm+'.json'))
        check(H(snap)==obj(src/'evalM1/design.json')['policies'][arm],'snapshot mismatch')
        versions[name]=dict(skills=snap['skills'],selected=[],removed=[],replace=name=='C_old_steps')
    return versions


def validate_inputs(src):
    # Never use a modified source in place of the sealed training archive.
    for rel,dig in obj(src/'evalM1/code.json').items():
        p=src/'blind'/rel
        check(p.resolve().is_relative_to((src/'blind').resolve()) and hashlib.sha256(p.read_bytes()).hexdigest()==dig, 'source mismatch '+rel)
    for n in ['experiments/evaluation/compare.py','experiments/evaluation/rescore.py','data/mastermind/groups.csv']:
        check((ROOT/n).is_file(),'missing '+n)


def validate_lock(root, lock):
    """Check both the published run with its archived sources and new local runs."""
    plan = lock["plan"]
    check(H(plan) == lock["lock"], "evaluation plan changed")
    published = obj(ROOT / "results/inference_metadata.json")["planned"]
    if lock["lock"] == published:
        # A published plan commits to the files in the original, extracted archive.
        archive = root.resolve().parent
        for name, expected in plan["hashes"].items():
            path = (archive / name).resolve()
            check(path.is_relative_to(archive) and path.is_file(), "missing archive file " + name)
            check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "archive changed " + name)
    else:
        check(lock["lock"] == obj(root / "preflight.json")["planned"], "preflight mismatch")
        check(plan["hashes"] == source_hashes("evaluation"), "evaluation sources changed")


def reserve(src,count,extra):
    from rsi_skill_pro import pilot
    import textarena as ta
    old={z['case_id'] for z in rows(src/'reserved_mm.csv')}
    check(len(old)==248,'incorrect exclusion set')
    if extra:
        old.update(z.strip() for z in extra.read_text(encoding='utf-8-sig').splitlines() if z.strip())
    used=set(old)
    cases=[]
    for seed in range(971000,990000):
        e,c,p=pilot.boot(ta,TASK,seed)
        if c in used:
            continue
        check((c,p)==pilot.boot(ta,TASK,seed)[1:],'reset mismatch')
        cases.append(dict(seed=seed,case_id=c,initial_hash=H(p)))
        used.add(c)
        if len(cases)==count:
            break
    check(len(cases)==count,'insufficient new cases')
    return cases,sorted(old)


def order(cases,arms):
    rng=random.Random(752461)
    jobs=[]
    for case in cases:
        names=list(arms)
        rng.shuffle(names)
        jobs.extend(dict(case=case,arm=a) for a in names)
    return jobs


def execute(opt):
    check(__debug__,'do not use optimized Python')
    src=opt.source.resolve()
    validate_inputs(src)
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','requires free GPU 0')
    check(os.environ.get('TASK')==TASK,'wrong task')
    check(P((os.getenv('MODEL_PATH') or os.environ['M7'])).resolve()==P(obj(src/'evalM1/common.json')['model']).resolve(),'wrong model')
    check(P.cwd()!=src and not P('start.monotonic').exists(),'use a new empty run directory')
    start=time.monotonic()
    P('start.monotonic').write_text(str(start))
    from rsi_skill_pro import rollout, engine
    from rsi_skill_pro.agent import run as upstream
    from rsi_skill_pro.agent.data_structures import Skill
    from rsi_skill_pro.agent.audit import snapshot
    check(P(rollout.__file__).resolve()==(ROOT/'rsi_skill_pro/rollout.py').resolve(),'wrong rollout')
    check(P(upstream.__file__).resolve()==(ROOT/'rsi_skill_pro/agent/run.py').resolve(),'wrong run')
    arms=policies(src)
    cases,omit=reserve(src,opt.n,opt.exclude)
    jobs=order(cases,arms)
    plan=dict(arms=arms,order=jobs,omitted=omit,task=TASK,protocol=obj(src/'evalM1/common.json'),
              primary='mean across six matched-minus-full differences per new case',seed=752461,
              hashes=source_hashes("evaluation"))
    lock=H(plan)
    save(P('locked.json'),dict(lock=lock,plan=plan))
    print('Locked',lock,len(jobs),'games',flush=True)
    fixed={sid(s):s for s in arms['C']['skills']}
    child=Skill(**fixed[HERO])
    old=Skill(**fixed[PARENT])
    child_text=child.format_for_llm()
    alt=copy.deepcopy(child)
    alt.policy=copy.deepcopy(old.policy)
    alt_text=alt.format_for_llm()
    check(child_text!=alt_text,'no actual ablation')
    save(P('render_check.json'),dict(original=child_text,substitution=alt_text))
    base_ids={sid(s) for s in arms['B']['skills']}
    mdp=upstream.SkillMDP.__new__(upstream.SkillMDP)
    build=rollout.build
    e=engine.Engine()
    try:
        e.start(P('runtime'),42,False,opt.minutes*60)
        with open('episodes.jsonl','x',encoding='utf-8') as f:
            for i,job in enumerate(jobs):
                if engine.elapsed()>=opt.minutes*60-15:
                    print('time budget, incomplete prefix'); break
                a=job['arm']
                pol=arms[a]
                case=job['case']
                pool=make_pool(pol['skills'])
                hits=[]
                def render(state,skill_text,task):
                    if skill_text==child_text:
                        hits.append(e.context['step'])
                        if pol['replace']:
                            skill_text=alt_text
                    return build(state,skill_text,task)
                # Only change the action prompt. The controller reads the original unmodified skill.
                with patch.object(rollout,'build',render):
                    row,exp,_=rollout.play(e,mdp,pool,case,case['case_id']+'-'+a,0.,base_ids,a,0)
                check(row['case_id']==case['case_id'] and str(row['seed'])==str(case['seed']) and snapshot(pool)==pol['skills'],'episode drift')
                transitions=exp.transitions
                check(hits==[k+1 for k,t in enumerate(transitions) if t['skill_id']==HERO],'intervention mismatch')
                chosen=set(pol['selected'])
                row.update(index=i,lock=lock,policy_hash=H(pol),hero_steps=len(hits),
                           selected_steps=sum(t['skill_id'] in chosen for t in transitions),
                           selected_executed=sorted({t['skill_id'] for t in transitions if t['skill_id'] in chosen}),
                           selected_survived=sorted({sid(x) for x in pol['skills']} & chosen))
                print(json.dumps(row,allow_nan=False),file=f,flush=True)
                print('progress',i+1,'/',len(jobs),'wall',round(engine.elapsed(),1),flush=True)
    finally:
        e.close()
        save(P('timing.json'),dict(seconds=time.monotonic()-start))
    print('Done. Run score after checking completeness.')


def score(folder):
    raw=obj(folder/'locked.json')
    plan=raw['plan']
    check(H(plan)==raw['lock'],'lock changed')
    check(H(plan['arms']['C']['skills'])==H(plan['arms']['C_old_steps']['skills']),'ablation drift')
    jobs=plan['order']
    arms=plan['arms']
    check(set(arms)=={t+'_'+k for t in TAGS for k in ('matched','full')}|{'B','C','C_old_steps'},'arms')
    data=defaultdict(dict)
    recorded=list(lines(folder/'episodes.jsonl'))
    check(len(recorded)==len(jobs),'incomplete test; retain partial logs, do not report complete results')
    excluded=set(plan['omitted'])
    for i,(r,job) in enumerate(zip(recorded,jobs)):
        a=job['arm']
        c=job['case']['case_id']
        check(r['case_id']==c and r['arm']==a and c not in excluded and r['seed']==job['case']['seed'],'case swap')
        check(r['lock']==raw['lock'] and r['index']==i and r['policy_hash']==H(arms[a]),'policy drift')
        check(r['status']=='ok' and a not in data[c] and math.isfinite(r['reward']) and r['success'] in (0,1),'invalid row')
        data[c][a]=r
    check(all(set(v)==set(arms) for v in data.values()),'incomplete paired test')
    contrasts={t:(t+'_matched',t+'_full') for t in TAGS}
    contrasts.update(replication=('C','B'),policy_steps=('C','C_old_steps'))
    cases=[]
    for c,rr in data.items():
        item=dict(case_id=c,seed=rr['B']['seed'])
        for k,(a,b) in contrasts.items():
            item[k]=rr[a]['reward']-rr[b]['reward']
            item[k+'_success']=rr[a]['success']-rr[b]['success']
            item[k+'_actions_changed']=int(rr[a]['action_hash']!=rr[b]['action_hash'])
        item['primary']=fmean(item[t] for t in TAGS)
        item['primary_success']=fmean(item[t+'_success'] for t in TAGS)
        cases.append(item)
    report=dict(n_cases=len(cases),records=len(recorded),primary=paired([r['primary'] for r in cases]),
                success=paired([r['primary_success'] for r in cases]),secondary={},arm_metrics={})
    for k in contrasts:
        report['secondary'][k]=dict(reward=paired([r[k] for r in cases]),success=paired([r[k+'_success'] for r in cases]),
                                     action_changes=sum(r[k+'_actions_changed'] for r in cases))
    for a in arms:
        v=[r[a] for r in data.values()]
        acc={k:fmean(r[k] for r in v) for k in ['reward','success','invalid','steps','hero_steps','selected_steps','seconds','in_tokens','out_tokens']}
        acc['selected_ids']=arms[a]['selected']
        acc['survived']=v[0]['selected_survived']
        acc['exposure_cases']={u:sum(u in r['selected_executed'] for r in v) for u in acc['selected_ids']}
        acc['hero_cases']=sum(r['hero_steps']>0 for r in v)
        report['arm_metrics'][a]=acc
    write(folder/'paired_cases.csv',cases)
    save(folder/'summary.json',report)
    print(json.dumps(report['primary']))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    b=a.add_subparsers(dest='cmd',required=True)
    x=b.add_parser('run')
    x.add_argument('source',type=P)
    x.add_argument('--n',type=int,choices=[16,24,32],default=32)
    x.add_argument('--minutes',type=int,default=75)
    x.add_argument('--exclude',type=P)
    b.add_parser('score').add_argument('folder',type=P)
    b.add_parser('check').add_argument('source',type=P)
    args=a.parse_args()
    if args.cmd=='run':
        execute(args)
    elif args.cmd=='check':
        validate_inputs(args.source)
        for tag,arms in decisions(args.source).items():
            print(tag, {m:v['selected'] for m,v in arms.items()})
    else:
        score(args.folder)
