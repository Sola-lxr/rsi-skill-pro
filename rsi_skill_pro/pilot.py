"""Run a real TextArena diagnostic on one local model. A=no skill, H=fixed text. No training here."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import fmean, median
import time
import traceback
from rsi_skill_pro.paired import H, case_id, check, save

TASKS = {
    'FrozenLake-v0': (
        'one direction in [up], [down], [left], [right]',
        'Locate the player and goal on the current board. Consider neighboring squares, avoid holes and walls, and prefer a safe move toward the goal. If blocked, move around the obstacle and avoid cycling.',
        r'\[(?:up|down|left|right|w|a|s|d)\]'),
    'Hangman-v0': (
        'one letter or one word inside square brackets',
        'Inspect the visible word pattern and all prior guesses. Prefer frequent untried letters including vowels. Avoid repeated letters and only guess a whole word when confident.',
        r'\[[A-Za-z]+\]'),
    'GuessTheNumber-v0-hardcore': (
        'one decimal integer inside square brackets',
        'Keep an inclusive lower bound and upper bound. A higher hint raises the lower bound above the last guess. A lower hint reduces the upper bound below the last guess. Guess an untried integer near the middle of the remaining interval.',
        r'\[[0-9]+\]'),
    'Mastermind-v0': (
        'four distinct digits from 1 through 6 separated by single spaces inside square brackets',
        'Use black pegs for exact placements and white pegs for correct digits at incorrect positions. Check guesses against accumulated feedback and do not repeat a previous guess.',
        r'\[[1-6] [1-6] [1-6] [1-6]\]'),
}


def prompt(task, public, strategy):
    fmt = TASKS[task][0]
    return (public+'\nStrategy to apply silently:\n'+strategy+'\n\nUse the public feedback. '
            'Your entire answer must be a single line containing '+fmt+'. No tags or explanations.')


def boot(ta, task, seed):
    old = random.getstate()
    try:
        random.seed(seed)
        env = ta.make(env_id=task)
        env.reset(num_players=1, seed=seed)
        cid = case_id(task,env.state.game_state)
        player,public = env.get_observation()
        check(player==0 and isinstance(public,str) and public.strip(),'bad initial observation')
        return env,cid,public
    finally:
        random.setstate(old)


def solved(task, st, action):
    if task=='FrozenLake-v0':
        return tuple(st['player_pos'])==tuple(st['goal_pos'])
    if task=='Hangman-v0':
        return st['current_board']==st['target_letters']
    if task=='Mastermind-v0':
        return bool(st['history'] and st['history'][-1]['black']==len(st['secret_code']))
    matched = re.fullmatch(r'\[([0-9]+)\]',action)
    return bool(matched and int(matched[1])==int(st['game_number']))


class Local:
    def __init__(self, path):
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        self.tok = AutoTokenizer.from_pretrained(str(path),local_files_only=True)
        self.sp = SamplingParams(temperature=0.,top_p=1.,max_tokens=128,seed=42)
        self.llm = LLM(model=str(path),tensor_parallel_size=1,max_model_len=8192,max_num_seqs=16,
                       enable_prefix_caching=True,gpu_memory_utilization=.70,seed=42,generation_config='vllm')
    def __call__(self, text):
        ids = list(self.tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,add_generation_prompt=True))
        check(len(ids)+128<=8192,'context overflow; do not truncate')
        x = self.llm.generate([dict(prompt_token_ids=ids)],self.sp,use_tqdm=False)[0]
        check(list(x.prompt_token_ids)==ids,'prompt mismatch')
        y = x.outputs[0]
        return dict(ids=ids,text=y.text,outids=list(y.token_ids),finish=y.finish_reason)
    def close(self):
        close = getattr(getattr(getattr(self.llm,'llm_engine',None),'engine_core',None),'shutdown',None)
        if callable(close):
            close()


def play(task,seed,arm,startup,call,raw,deadline):
    env,cid,public = startup
    started = time.monotonic()
    row = dict(task=task,case_id=cid,seed=seed,arm=arm,initial_hash=H(public),steps=0,invalid=0,
               bad_format=0,length=0,in_tokens=0,out_tokens=0,status='incomplete')
    strategy = TASKS[task][1] if arm=='H' else ''
    actions = []
    for j in range(1,129):
        if time.monotonic()>=deadline:
            row['status']='budget'
            break
        text = prompt(task,public,strategy)
        generated = call(text)
        candidate = generated['text'].strip()
        ok = bool(generated['finish']=='stop' and re.fullmatch(TASKS[task][2],candidate,re.I))
        action = candidate if ok else '[]'
        done,info = env.step(action=action)
        invalid = bool(env.state.error_count or env.state.game_info[0].get('invalid_move',False))
        actions.append(action)
        row['steps'] = j
        row['invalid'] += invalid
        row['bad_format'] += not ok
        row['length'] += generated['finish']=='length'
        row['in_tokens'] += len(generated['ids'])
        row['out_tokens'] += len(generated['outids'])
        print(json.dumps(dict(task=task,case_id=cid,seed=seed,arm=arm,step=j,prompt=text,action=action,
                              done=bool(done),invalid=invalid,**generated),ensure_ascii=False),file=raw,flush=True)
        if done:
            win = solved(task,env.state.game_state,action)
            rewards, game_info = env.close()
            r = float(rewards[0])
            check(math.isfinite(r),'missing terminal reward')
            row.update(status='ok',reward=r,success=int(win),reason=str(game_info[0].get('reason','')))
            break
        player,public = env.get_observation()
        check(player==0 and isinstance(public,str) and public.strip(),'bad observation')
    row.update(action_hash=H(actions),seconds=time.monotonic()-started)
    return row


def screen(ta,task,call,deadline,n,seed0,excluded,raw,log):
    used = set(excluded)
    complete = []
    attempted = 0
    for seed in range(seed0,seed0+100*n):
        if len(complete)>=n or time.monotonic()>=deadline:
            break
        start1 = boot(ta,task,seed)
        cid = start1[1]
        if cid in used:
            continue
        used.add(cid)
        start2 = boot(ta,task,seed)
        check(start1[1:]==start2[1:],'seed did not restore identical case and observation')
        group = {}
        attempted += 1
        for a,start in zip(('AH' if attempted%2 else 'HA'),(start1,start2)):
            row = play(task,seed,a,start,call,raw,deadline)
            print(json.dumps(row,ensure_ascii=False),file=log,flush=True)
            print(task,attempted,a,row['status'],row['steps'],round(row['seconds'],2),flush=True)
            if row['status']!='ok':
                break
            group[a] = row
        if len(group)==2:
            complete.append(group)
    report = dict(task=task,pairs=len(complete),attempted=attempted)
    if not complete:
        return report
    for a in 'AH':
        data = [v[a] for v in complete]
        steps = sum(r['steps'] for r in data)
        report[a] = dict(mean_reward=fmean(r['reward'] for r in data),wins=sum(r['success'] for r in data),
                         reward_levels=len(set(r['reward'] for r in data)),invalid_rate=sum(r['invalid'] for r in data)/steps,
                         format_rate=1-sum(r['bad_format'] for r in data)/steps,median_seconds=median(r['seconds'] for r in data))
    report['action_changes'] = sum(v['A']['action_hash']!=v['H']['action_hash'] for v in complete)
    report['dev_H_minus_A'] = fmean(v['H']['reward']-v['A']['reward'] for v in complete)
    return report


def run(args):
    start = time.monotonic()
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','GPU 0 only')
    check(args.model.is_dir() and 1<=args.pairs<=16 and args.seconds>0,'bad model or budget')
    tasks = args.tasks.split(',')
    check(len(set(tasks))==len(tasks) and set(tasks)<=set(TASKS),'unknown or duplicated task')
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if 'Hangman-v0' in tasks:
        try:
            import nltk
            from nltk.corpus import words
            check(bool(words.words()[:1]),'missing local words')
            def offline_download(*a,**kw):
                if a and a[0]=='words':
                    return True
                raise OSError('offline pilot: no nltk download')
            nltk.download = offline_download
        except Exception as e:
            tasks.remove('Hangman-v0')
            save(args.out/'hangman_skip.json',dict(reason=repr(e)))
    import textarena as ta
    check(tasks,'no tasks left')
    model = Local(args.model.resolve())
    reports = []
    ready = time.monotonic()-start
    try:
        with (args.out/'raw.jsonl').open('x',encoding='utf-8') as raw,(args.out/'pilot.jsonl').open('x',encoding='utf-8') as log:
            for i,task in enumerate(tasks):
                now = time.monotonic()
                if now>=start+args.seconds:
                    break
                deadline = now+(start+args.seconds-now)/(len(tasks)-i)
                try:
                    excluded = set()
                    if task=='Mastermind-v0':
                        check(args.exclude and args.exclude.is_file(),'supply all used and reserved Mastermind codes first')
                        codes = set(args.exclude.read_text(encoding='utf-8-sig').split())
                        check(len(codes)>=142 and all(re.fullmatch('[1-6]{4}',z) and len(set(z))==4 for z in codes),'verify exclusion list')
                        excluded = {H(list(map(int,z))) for z in codes}
                    rep = screen(ta,task,model,deadline,args.pairs,args.seed,excluded,raw,log)
                except Exception:
                    rep = dict(task=task,error=traceback.format_exc())
                reports.append(rep)
                save(args.out/(task+'.json'),rep)
                print(json.dumps(rep,ensure_ascii=False),flush=True)
    finally:
        model.close()
        save(args.out/'pilot_summary.json',dict(model=str(args.model),phase='development_only',reports=reports,ready_s=ready,
                                                wall_s=time.monotonic()-start,requested_tasks=args.tasks,requested_pairs=args.pairs))


if __name__=='__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for k in ('model','out'):
        a.add_argument('--'+k,type=Path,required=True)
    a.add_argument('--tasks',default='FrozenLake-v0,GuessTheNumber-v0-hardcore')
    a.add_argument('--pairs',type=int,default=6)
    a.add_argument('--seed',type=int,default=622600)
    a.add_argument('--seconds',type=int,default=600)
    a.add_argument('--exclude',type=Path)
    run(a.parse_args())
