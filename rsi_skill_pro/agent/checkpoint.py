"""Publish only fully committed iterations. Private pickle, only for this project's own worker."""
import os, random, pickle, time, json, subprocess, sys
from pathlib import Path
import numpy as np
from rsi_skill_pro.agent.audit import audit

def paths(i):
    name=f'iter_{i:03d}'
    return (Path('data/baseline',name+'.partial'),Path('data/baseline',name+'.jsonl'),Path('checkpoints',name+'.pkl'))

def signature(mdp):
    return (mdp.args.agent_name,mdp.args.seed,mdp.args.select_type,mdp.args.episodes_per_iter,
            mdp.args.pool_size,os.environ['LP_MODE'],os.getenv('CHAT_FORMAT','raw'))

def restore(mdp):
    i=0
    while paths(i+1)[2].exists():
        i+=1
        part,out,ck=paths(i)
        if not out.exists():os.replace(part,out)
    if not i:return 0
    with paths(i)[2].open('rb') as f: state=pickle.load(f)
    assert state['signature']==signature(mdp)
    mdp.skill_pool=state['pool']
    mdp.skill_evolver.experience_buffer=state['buffer']
    mdp.task_baselines=state['ema']
    mdp.global_baseline=state['global']
    mdp.warm_up_flag=state['warm']
    random.setstate(state['random'])
    np.random.set_state(state['numpy'])
    print('Restored committed iteration',i)
    return i

def begin(mdp,i):
    part,out,ck=paths(i)
    assert not out.exists() and not ck.exists()
    if part.exists():part.rename(Path('logs',part.name+'.'+str(time.time_ns())))
    audit.begin(str(part),i)
    audit.emit('config',settings=vars(mdp.args),lp_mode=os.environ['LP_MODE'],pid=os.getpid(),
               timestamp=time.time(),restart=bool(i>1 and i==mdp.start_iteration+1),
               chat_format=os.getenv('CHAT_FORMAT','raw'))

def save(mdp,i):
    part,out,ck=paths(i)
    audit.emit('commit',timestamp=time.time())
    audit.close()
    state=dict(signature=signature(mdp),pool=mdp.skill_pool,buffer=mdp.skill_evolver.experience_buffer,
               ema=mdp.task_baselines,global_baseline=mdp.global_baseline,warm=mdp.warm_up_flag,
               random=random.getstate(),numpy=np.random.get_state())
    state['global']=state.pop('global_baseline')
    temp=ck.with_suffix('.tmp')
    with temp.open('wb') as f:
        pickle.dump(state,f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,ck)
    os.replace(part,out)
    print('COMMIT',i,out,flush=True)
    # An optional external analysis hook is not part of the released agent.
    hook = os.getenv('CHECKPOINT_ANALYZER')
    if hook:
        subprocess.run([sys.executable, hook], check=True)

def target():
    if not paths(20)[2].exists():return 20
    for i in range(1,21):
        part,out,_=paths(i)
        with (out if out.exists() else part).open() as f:
            parents={r['parent_id'] for line in f if '"candidate"' in line and
                     (r:=json.loads(line))['type']=='candidate' and r['valid'] and r['best']}
        if len(parents)>=2:return 20
    return 50
