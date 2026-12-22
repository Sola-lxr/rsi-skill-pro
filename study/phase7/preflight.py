from phase7 import *
import importlib.metadata as md
from data_structures import Skill
import pilot
src=P(os.environ['SRC'])
validate_inputs(src)
arms=policies(src)
cases,omit=reserve(src,32,None)
jobs=order(cases,arms)
assert len(jobs)==480 and len({x['case_id'] for x in cases})==32
assert len(omit)==248 and not set(omit).intersection(x['case_id'] for x in cases)
for c in cases:assert {j['arm'] for j in jobs if j['case']==c}==set(arms)
assert all((HERE/n).is_file() for n in ['phase7.py','recheck.py'])
assert arms['C']['skills']==arms['C_old_steps']['skills']
assert arms['C']['replace']==False and arms['C_old_steps']['replace']
assert (src/'blind/pilot.py').resolve()==P(pilot.__file__).resolve()
plan=dict(arms=arms,order=jobs,omitted=omit,task=TASK,protocol=obj(src/'evalM1/common.json'),primary='mean across six matched-minus-full differences per new case',seed=752461,hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['phase7.py','recheck.py','data/M_groups.csv']})
save(P('preflight.json'),dict(planned=H(plan),versions={k:md.version(k) for k in ['textarena','vllm','torch','transformers','sentence-transformers']},jobs=len(jobs),unique=len(cases),excluded=len(omit),all_full_maintenance_verified=True))
print('PASS',H(plan),len(jobs))
