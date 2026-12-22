"""Audit upstream raw prompt tokenization. Never substitute another token's score."""
from math import isfinite
import os,time,math

def prepare(tok,p,t,mode):
    prefix=tok.encode(p,add_special_tokens=False)
    combined=tok.encode(p+t,add_special_tokens=False)
    actual=tok.encode(p+t,add_special_tokens=True)
    aligned=(prefix==combined[:len(prefix)] and actual==combined
             and tok.decode(combined[len(prefix):],skip_special_tokens=False)==t)
    if not aligned and mode=='strict':
        raise ValueError('Upstream prompt boundary/BOS mismatch. Use a separate explicit_ids run.')
    if mode=='explicit_ids':
        prefix=tok.encode(p,add_special_tokens=True)
        combined=prefix+tok.encode(t,add_special_tokens=False)
    if not prefix or (t and len(combined)==len(prefix)):raise ValueError('Unscorable token span')
    return combined,len(prefix),aligned

def extract(result,ids,start):
    rows=result.prompt_logprobs
    if list(result.prompt_token_ids)!=ids or rows is None or len(rows)!=len(ids):
        raise ValueError('prompt_logprobs ids/length mismatch')
    values=[]
    for i in range(start,len(ids)):
        if not rows[i] or ids[i] not in rows[i]:
            raise ValueError(f'Missing target token {ids[i]} at position {i}')
        lp=float(rows[i][ids[i]].logprob)
        if not isfinite(lp) or lp>1e-5:raise ValueError('Invalid log probability')
        values.append(lp)
    return values

def score(model,prompts,targets):
    from rsi_skill_pro.agent.audit import audit
    from vllm import SamplingParams
    import torch
    mode=os.environ.get('LP_MODE','strict')
    if mode not in ('strict','explicit_ids'):raise ValueError(mode)
    spans=[prepare(model.tokenizer,p,t,mode) for p,t in zip(prompts,targets,strict=True)]
    batch=[p+t for p,t in zip(prompts,targets)] if mode=='strict' else [dict(prompt_token_ids=s[0]) for s in spans]
    start=time.perf_counter()
    results=model.llm.generate(batch,SamplingParams(max_tokens=1,prompt_logprobs=1),use_tqdm=False)
    elapsed=time.perf_counter()-start
    values=[];details=[]
    for out,(ids,pos,aligned) in zip(results,spans,strict=True):
        v=extract(out,ids,pos)
        values.append(sum(v))
        details.append(dict(start=pos,total=len(ids),aligned=aligned,empty_action=not v,
                            first_id=ids[0],first_null=out.prompt_logprobs[0] is None,
                            action_ids=ids[pos:],logprobs=v,
                            ranks=[out.prompt_logprobs[i][ids[i]].rank for i in range(pos,len(ids))]))
    audit.model(results,elapsed,'logprob',mode=mode,spans=details)
    return torch.tensor(values,dtype=torch.float32)
