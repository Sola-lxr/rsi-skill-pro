from play6 import *
from hashlib import sha256
import shutil,paired
BASE=P(__file__).resolve().parent
def sources():
 files=[BASE/k for k in ['engine6.py','play6.py','pilot.py','paired.py','evaluate.py','legacy.py','design6.py']]+list((BASE/'skill').rglob('*.py'))
 return {str(f.relative_to(BASE)):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
def protocol():
 return dict(task=TASK,model=MODEL,version=H(sources()),template='native user + generation prompt',action='pilot.prompt strict single line else []',
  decode=dict(temp=0.,top_p=1.,seed=42,act=128,route=1024,termination=1024,context=32768),steps_guard=128,
  env='textarena 0.7.4 default',epsilon=0,controller='llm_model',gain_gt=-.015,young_lt=3,max_age=8)
def plan(tag,seed,n,arms,previous=None):
 pref='F' if TASK.startswith('Frozen') else 'M'
 idx=seed-62260
 src=P('train'+pref+str(idx))
 folder=P(tag);folder.mkdir()
 config=protocol()
 save(folder/'code.json',sources())
 save(folder/'common.json',config)
 data=table(P(os.getenv('RESERVED','reserved.csv')))
 assert 0<n<=48
 tests=cases('test')[:n];assert len(tests)==n
 testids={x['case_id'] for x in tests}
 with (folder/'cases.csv').open('x') as f:
  w=csv.writer(f);w.writerow(['split','case_id','seed'])
  for r in data:
   k=r['split']
   if k=='test' and r['case_id'] not in testids:k='excluded'
   w.writerow([k,r['case_id'],r['seed']])
 save(folder/'init_hashes.json',{d['case_id']:d['initial_hash'] for d in data})
 refs={'A':[], 'B':read(src/'B.json'),'C':read(src/'C.json')}
 assert refs['B']==read(P('smoke/initial.json')) and len(refs['B'])==6
 if 'D' in arms:
  assert pref=='F'
  refs['D']=read(P('train'+str(idx))/'C.json')
 policies={}
 for a in arms:
  obj=dict(**config,menu='literal' if a=='D' else 'stable_duplicates',skills=refs[a])
  save(folder/(a+'.json'),obj);policies[a]=H(obj)
 assert policies['C']!=policies['B']
 if previous:assert read(P(previous)/'design.json')['policies']['B']==policies['B']
 design=dict(task=TASK,model=MODEL,protocol=H(config),primary='C-B',training_seed=seed,policies=policies,
    code_version=config['version'],shared_B_from=previous,initial_hashes=H(read(folder/'init_hashes.json')),
    study='primary' if idx==1 and pref=='F' else 'secondary')
 save(folder/'design.json',design)
 lock=paired.freeze(folder)
 with open('pretest_locks.txt','a') as f:print(tag,lock,file=f)
 print(tag,lock,n,arms)
if __name__=='__main__':
 pref=sys.argv[1];num=int(sys.argv[2])
 plan(pref+'1',62261,num,sys.argv[3])
 if len(sys.argv)>4:plan(pref+'2',62262,num,sys.argv[4],pref+'1')
