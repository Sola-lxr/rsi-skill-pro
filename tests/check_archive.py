"""Checks real archive reconstitution and synthetic scoring on CPU, with no environment/model imports."""
from pathlib import Path as P
import argparse
import tempfile
import json
from experiments.evaluation.compare import TAGS, sid, obj, H, check, decisions, validate_inputs, order, save, score, PARENT, HERO


def test(src):
    validate_inputs(src)
    v=decisions(src)
    assignments={tag+'_'+arm:dict(selected=r['selected'],skills=r['pre_maintenance']) for tag,arms in v.items() for arm,r in arms.items()}
    for tag in TAGS:
        s=assignments[tag+'_full']['skills']
        check(s==obj(src/('train'+tag[:2])/('round'+tag[-1]+'.json')),'archived full branch unexpected')
    for a in ['B','C','C_old_steps']:
        assignments[a]=dict(skills=obj(src/'evalM1'/(a[0]+'.json'))['skills'],selected=[])
    child={sid(s):s for s in assignments['C']['skills']}
    check(child[HERO]['policy']!=child[PARENT]['policy'],'no intervention')
    # Synthetic, deliberately different per checkpoint; average by case, not over pseudo-replicates.
    cases=[dict(seed=i,case_id=H(i)) for i in range(4)]
    plan=dict(arms=assignments,order=order(cases,assignments),omitted=[])
    with tempfile.TemporaryDirectory() as tmp:
        p=P(tmp)
        lid=H(plan)
        save(p/'locked.json',dict(lock=lid,plan=plan))
        records=[]
        for i,j in enumerate(plan['order']):
            a=j['arm']
            r=.25 if a=='M1r3_matched' else 0.
            records.append(dict(index=i,**j['case'],arm=a,lock=lid,policy_hash=H(assignments[a]),status='ok',success=0,reward=r,
                invalid=0,hero_steps=0,selected_steps=0,selected_executed=[],selected_survived=[],steps=1,seconds=1,
                action_hash=H([r]),in_tokens=2,out_tokens=1))
        def attempt(sample,fail):
            (p/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in sample))
            try:
                score(p)
            except ValueError:
                if fail:
                    return
                raise
            check(not fail,'bad input accepted')
        attempt(records[:-1],True)
        attempt(records[::-1],True)
        attempt([dict(records[0],policy_hash='invalid')]+records[1:],True)
        attempt(records,False)
        summary=obj(p/'summary.json')
        check(summary['primary']['n']==4 and abs(summary['primary']['mean']-.25/6)<1e-9,'paired estimate')
    print('PASS. Reconstructed 6 archived full snapshots. Synthetic scoring and failure guards passed. No inference.')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('source',type=P)
    test(a.parse_args().source)
