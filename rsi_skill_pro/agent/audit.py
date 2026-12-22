"""Append-only instrumentation. No sampling or mutation of policy, skills or rewards."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import json, os, threading, time, math, re
from pathlib import Path

def ident(skill):
    if skill is None:return None
    content=[skill.name,skill.version,skill.initiation,skill.policy,skill.termination]
    return f'{skill.name}@{skill.version}:'+sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()[:16]

def snapshot(pool):
    return [asdict(s) for s in pool.get_all()]

class Audit:
    def __init__(self):
        self.stream=None
        self.answer=None
        self.stage=None
        self.monitor=None
        self.meta={}
        self.calls=[]
        self.step_id=None
    def begin(self,path,iteration_id):
        self.close()
        self.stream=open(path,'a',encoding='utf8',buffering=1)
        self.meta=dict(iteration_id=iteration_id,episode_id=None,task_id=None,branch='baseline')
        self.answer=None
        self.step_id=None
        self.calls=[]
        if self.monitor is None and os.getenv('CUDA_VISIBLE_DEVICES'):
            from vllm.third_party import pynvml as nv
            nv.nvmlInit()
            self.gpus=[nv.nvmlDeviceGetHandleByIndex(int(k)) for k in os.environ['CUDA_VISIBLE_DEVICES'].split(',')]
            def watch():
                while True:
                    if self.stage:self.sample()
                    time.sleep(.05)
            self.monitor=threading.Thread(target=watch,daemon=True)
            self.monitor.start()
    def sample(self):
        if self.monitor is not None:
            from vllm.third_party import pynvml as nv
            used=sum(nv.nvmlDeviceGetMemoryInfo(g).used for g in self.gpus)/1048576
            self.peak=max(self.peak,used)
    def episode(self,episode_id,task_id,branch,answer):
        self.meta.update(episode_id=episode_id,task_id=task_id,branch=branch)
        self.answer=answer
        self.step_id=None
    def bind(self,env):
        game=env.state.game_state
        if self.answer is not None:
            assert len(set(self.answer))==4 and set(self.answer)<=set(range(1,7))
            assert not game['history'] and env.state.turn==0
            game['secret_code']=list(self.answer)
            assert env.state.game_state['secret_code']==self.answer
        else:
            self.meta['task_id']=''.join(map(str,game['secret_code']))
    def emit(self,kind,**kw):
        if self.stream:
            line=dict(self.meta,type=kind,**kw)
            self.stream.write(json.dumps(line,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())+'\n')
    def sync(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())
    def close(self):
        if self.stream:
            self.sync()
            self.stream.close()
            self.stream=None
    @contextmanager
    def cost(self,stage):
        if not self.stream:
            yield
            return
        assert self.stage is None,(self.stage,stage)
        self.peak=0
        self.stage=stage
        self.sample()
        self.stats=dict(calls=0,input_tokens=0,output_tokens=0,errors=0)
        start=time.perf_counter()
        try:yield
        except BaseException as e:
            self.stats['errors']+=1
            self.emit('error',stage=stage,error=type(e).__name__)
            raise
        finally:
            elapsed=time.perf_counter()-start
            self.sample()
            self.stage=None
            self.emit('cost',stage=stage,seconds=elapsed,peak_mib=self.peak,**self.stats)
    def model(self,outputs,elapsed,purpose,**extra):
        if not self.stream:return
        assert self.stage is not None
        values=dict(input_tokens=sum(len(o.prompt_token_ids) for o in outputs),
                    output_tokens=sum(len(o.outputs[0].token_ids) for o in outputs))
        self.stats['calls']+=1
        for name,val in values.items(): self.stats[name]+=val
        if purpose!='logprob':
            self.calls.append(dict(**values,seconds=elapsed,stage=self.stage,purpose=purpose))
        o=outputs[0].outputs[0]
        self.emit('inference',stage=self.stage,step_id=self.step_id,purpose=purpose,seconds=elapsed,
                  requests=len(outputs),response=o.text if purpose!='logprob' else None,
                  finish=o.finish_reason,**values,**extra)
    def step(self,transit,skill,available,selected,previous,stop,reward,invalid):
        totals={k:sum(c[k] for c in self.calls) for k in ('input_tokens','output_tokens','seconds')}
        self.emit('step',**transit,step_id=self.step_id,reward=reward,skill_name=getattr(skill,'name',None),
                  available=available,selected=selected,selection=ident(skill) if selected else None,
                  previous=ident(previous),previous_termination=getattr(previous,'termination',None),
                  termination=getattr(skill,'termination',None),stop=stop,invalid=invalid,calls=self.calls,**totals)
        self.calls=[]
    def candidate(self,old,skill,idx,mode,exps,base,old_p,new_p,j):
        import numpy as np
        rows=[]
        start=0
        self_sum=0.
        for exp in exps:
            n=len(exp.transitions)
            if not n:continue
            adv=float(exp.reward-base.get(exp.env_name,0.))/n
            end=start+n
            self_sum+=float((np.ones_like(old_p[start:end])*adv).sum())
            if skill is not None:
                ratio=np.exp(np.clip(new_p[start:end]-old_p[start:end],-10,10))
                cr=np.clip(ratio,.8,1.2)
                obj=np.minimum(ratio*adv,cr*adv)
                for t,tr in enumerate(exp.transitions):
                    rows.append(dict(**tr,episode_id=exp.eid,task_id=exp.tid,step_id=t+1,reward=exp.reward,
                        old_logprob=float(old_p[start+t]),new_logprob=float(new_p[start+t]),
                        probability_ratio=float(ratio[t]),advantage=adv,clipped_ratio=float(cr[t]),
                        clipped_score=float((cr*adv)[t]),unclipped_score=float((ratio*adv)[t]),objective=float(obj[t]),
                        match=tr['skill_id']==ident(old),evaluated_parent=ident(old),evaluated_candidate=ident(skill)))
            start=end
        if skill is not None:
            assert math.isfinite(j) and len(rows)==len(old_p)>0
            assert math.isclose(j,math.fsum(v['objective'] for v in rows)/len(rows),abs_tol=2e-6,rel_tol=1e-5)
        return dict(parent=asdict(old),parent_id=ident(old),candidate_index=idx,mode=mode,skill_id=ident(skill),
                    skill=asdict(skill) if skill else None,valid=skill is not None,j_score=j,self_j=self_sum/max(start,1),
                    validation=rows,history=[dict(episode_id=e.eid,task_id=e.tid,**asdict(e)) for e in exps])
audit=Audit()
