from experiments.evaluation.compare import *
import importlib.metadata as md
from rsi_skill_pro.agent.data_structures import Skill
from rsi_skill_pro import pilot


def main():
    src=P(os.environ['SRC'])
    validate_inputs(src)
    arms=policies(src)
    cases,omit=reserve(src,32,None)
    jobs=order(cases,arms)
    assert len(jobs)==480 and len({x['case_id'] for x in cases})==32
    assert len(omit)==248 and not set(omit).intersection(x['case_id'] for x in cases)
    for c in cases:assert {j['arm'] for j in jobs if j['case']==c}==set(arms)
    assert arms['C']['skills']==arms['C_old_steps']['skills']
    assert arms['C']['replace']==False and arms['C_old_steps']['replace']
    assert (ROOT/'rsi_skill_pro/pilot.py').resolve()==P(pilot.__file__).resolve()
    plan=dict(arms=arms,order=jobs,omitted=omit,task=TASK,protocol=obj(src/'evalM1/common.json'),primary='mean across six matched-minus-full differences per new case',seed=752461,hashes=source_hashes("evaluation"))
    save(P('preflight.json'),dict(planned=H(plan),versions={k:md.version(k) for k in ['textarena','vllm','torch','transformers','sentence-transformers']},jobs=len(jobs),unique=len(cases),excluded=len(omit),all_full_maintenance_verified=True))
    print('PASS',H(plan),len(jobs))


if __name__ == "__main__":
    main()
