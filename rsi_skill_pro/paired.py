"""CPU tools. Seal a test schedule, then audit complete paired returns. Standard library only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean


def check(ok, message):
    if not ok:
        raise ValueError(message)


def H(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def case_id(task, state):
    """Call with env.state.game_state immediately after reset. Evaluator only. Confirm fields on local version."""
    name = task.lower()
    if name.startswith('frozenlake'):
        data = [state['grid'],state['player_pos'],state['goal_pos']]
    elif name.startswith('mastermind'):
        data = list(map(int,state['secret_code']))
    elif name.startswith('hangman'):
        data = str(state['target_word']).strip().casefold()
    elif name.startswith('guessthenumber'):
        data = int(state['game_number'])
    else:
        raise ValueError('add an explicit identity for the task')
    return H(data)


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def is_digest(v):
    return bool(isinstance(v,str) and re.fullmatch('[0-9a-f]{64}',v))


def schedule(design, cases):
    check(all(isinstance(design.get(k),str) and design[k].strip() for k in ('task','model','protocol')),'task, model, protocol required')
    policies = design['policies']
    check(set(policies)<=set('ABCHD') and all(is_digest(x) for x in policies.values()),'need policy digests')
    primary = design['primary']
    check(primary in ('C-B','H-A','B-A') and set(primary.split('-'))<=set(policies),'invalid primary')
    check('D' not in policies or 'C' in policies,'D needs C')
    used = set()
    test = []
    for r in cases:
        s, c, seed = r['split'],r['case_id'],r['seed']
        check(s in ('pilot','train','dev','test','excluded') and is_digest(c) and str(seed).strip(),'bad case record')
        check(c not in used,'duplicate underlying case or split leakage '+c)
        used.add(c)
        if s=='test':
            test.append((c,str(seed)))
    check(test and (used - {x for x,_ in test}),'need test and prior cases')
    if primary=='C-B':
        check(any(r['split']=='train' for r in cases),'training cases missing')
    rng = random.Random(62261)
    order = []
    arms = sorted(policies)
    rng.shuffle(arms)
    for i,(c,seed) in enumerate(test):
        if i and i%len(arms)==0:
            rng.shuffle(arms)
        j = i%len(arms)
        for a in arms[j:]+arms[:j]:
            order.append(dict(case_id=c,seed=seed,arm=a,policy_hash=policies[a]))
    return dict(design=design,case_list_hash=H(cases),order=order,n_test=len(test))


def freeze(folder):
    s = schedule(read(folder/'design.json'),table(folder/'cases.csv'))
    check(not (folder/'episodes.csv').exists(),'seal before evaluation')
    save(folder/'locked.json',dict(lock_id=H(s),**s))
    return H(s)


def summarize(x):
    n = len(x)
    up,down = sum(v>1e-10 for v in x),sum(v< -1e-10 for v in x)
    m = fmean(x)
    loo = [(math.fsum(x)-v)/(n-1) for v in x] if n>1 else []
    varied = max(x)-min(x)>1e-10
    interval = None
    if n>=2 and varied:
        rng = random.Random(62262)
        b = sorted(fmean(rng.choices(x,k=n)) for _ in range(5000))
        interval = [b[124],b[4874]]
    return dict(n=n,mean=m,wins=up,ties=n-up-down,losses=down,
                paired_bootstrap_95=interval,constant_diffs=not varied,
                leave_one_out_range=[min(loo),max(loo)] if loo else None)


def score(folder, lock_id):
    locked = read(folder/'locked.json')
    check(locked.pop('lock_id')==H(locked)==lock_id,'lock inconsistent')
    check(locked==schedule(read(folder/'design.json'),table(folder/'cases.csv')),'plan modified after freeze')
    d = locked['design']
    rows = table(folder/'episodes.csv')
    check(0 < len(rows) <= len(locked['order']),'empty or additional records')
    results = {}
    for i,(e,r) in enumerate(zip(locked['order'],rows),1):
        check(all(e[k]==r[k] for k in e) and r['lock_id']==lock_id, f'case, seed, arm, order or policy changed at row {i}')
        check(r['status']=='ok' and is_digest(r['action_hash']),'non-complete episode or bad action digest')
        ints = {k:int(r[k]) for k in ('success','steps','invalid','skill_steps','new_steps','in_tokens','out_tokens')}
        reward, secs = float(r['reward']),float(r['seconds'])
        check(math.isfinite(reward) and math.isfinite(secs) and secs>=0,'nonfinite values')
        check(min(ints.values())>=0 and ints['steps']>0 and ints['success']<=1 and
              ints['invalid']<=ints['steps'] and ints['new_steps']<=ints['skill_steps']<=ints['steps'],'bad counts')
        check(r['arm']!='A' or ints['skill_steps']==0,'unexpected skill in A')
        check(r['arm'] not in 'ABH' or ints['new_steps']==0,'unexpected evolved skill')
        results.setdefault(r['case_id'],{})[r['arm']] = dict(**ints,reward=reward,seconds=secs,action_hash=r['action_hash'])
    full = [v for v in results.values() if set(v)==set(d['policies'])]
    finished = len(rows)==len(locked['order'])
    report = dict(lock_id=lock_id,task=d['task'],model=d['model'],primary=d['primary'],planned=locked['n_test'],
                  complete_cases=len(full),all_finished=finished,partial_case_count=len(results)-len(full),
                  interpretation='paired pilot' if finished else 'incomplete, descriptive prefix only',arms={},contrasts={})
    if not full:
        return report
    for a in d['policies']:
        values = [v[a] for v in full]
        summary = {key:fmean(t[key] for t in values) for key in ('reward','success','steps','seconds','in_tokens','out_tokens')}
        steps = sum(t['steps'] for t in values)
        summary.update(total_steps=steps,invalid_rate=sum(t['invalid'] for t in values)/steps,
                       skill_step_share=sum(t['skill_steps'] for t in values)/steps,
                       new_step_share=sum(t['new_steps'] for t in values)/steps,
                       cases_using_new=sum(t['new_steps']>0 for t in values))
        report['arms'][a] = summary
    for name in ('C-B','B-A','C-A','H-A','D-C'):
        a,b = name.split('-')
        if a not in d['policies'] or b not in d['policies']:
            continue
        deltas = [v[a]['reward']-v[b]['reward'] for v in full]
        wins = [v[a]['success']-v[b]['success'] for v in full]
        report['contrasts'][name] = dict(reward=summarize(deltas),success=summarize(wins),
            action_sequence_changed=sum(v[a]['action_hash']!=v[b]['action_hash'] for v in full),
            same_policy=d['policies'][a]==d['policies'][b])
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','score'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('--lock-id')
    args = parser.parse_args()
    if args.mode=='freeze':
        print(freeze(args.folder))
    else:
        if not args.lock_id:
            parser.error('score requires --lock-id from pre-run freeze')
        print(json.dumps(score(args.folder,args.lock_id),ensure_ascii=False,indent=2,allow_nan=False))
