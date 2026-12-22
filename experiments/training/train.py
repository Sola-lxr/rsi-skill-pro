from rsi_skill_pro.rollout import *
def train(e,path,seed,n,limit):
 import numpy as np
 from rsi_skill_pro.agent.skills.skill_pool import SkillPool
 from rsi_skill_pro.agent.skills.skill_evolution import SkillEvolution
 from rsi_skill_pro.agent.audit import ident,snapshot
 e.start(path,seed,True,limit)
 mdp=init()
 random.seed(seed);np.random.seed(seed)
 pool=SkillPool(max_size=10);ev=SkillEvolution(e)
 assert snapshot(pool)==read(P(os.getenv('INITIAL','smoke/initial.json')))
 base_ids={ident(o) for o in pool.skills}
 save(e.path/'B.json',snapshot(pool))
 baseline=0.
 for it in range(n):
  start=elapsed()
  eps=.3+it/100*(.05-.3)
  exps=[]
  for k,case in enumerate(cases('train')[5*it:5*it+5]):
   ep=f'{seed}-{it+1:02}-{k+1}'
   row,exp,used=play(e,mdp,pool,case,ep,eps,base_ids,'train',it+1)
   update(used,row['reward'],baseline)
   exps.append(exp)
   print(ep,round(elapsed(),1),row['steps'],len(used),round(row['seconds'],2),flush=True)
  avg=float(np.mean([x.reward for x in exps]))
  baseline=avg if baseline==0 else .9*baseline+.1*avg
  pool.update_pool_status()
  e.context=dict(iteration=it+1)
  e.event('pre',skills=snapshot(pool),baseline=baseline,epsilon=eps)
  evo=elapsed()
  results=ev.run_skill_evolution_with_verification(skill_pool=pool,new_experiences=exps,build_prompt_fn=build,baselines={TASK:baseline},
      acceptance_margin=0.,current_iteration=it+1,ablation_type='none')
  pre=snapshot(pool)
  t=elapsed()
  removed=pool.maintain()
  save(e.path/f'round{it+1}.json',snapshot(pool))
  log(e.path/'rounds.jsonl',iteration=it+1,avg=avg,baseline=baseline,epsilon=eps,results=results,added=pre,removed=removed,
      survivors=[ident(s) for s in pool.skills],buffers={k:len(v) for k,v in ev.experience_buffer.items()},interaction_s=evo-start,evolve_s=t-evo,maintain_s=elapsed()-t)
  print('completed',it+1,elapsed(),len(results),len(pool.skills),flush=True)
 save(e.path/'C.json',snapshot(pool))


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evolve skills for one or more training runs.")
    parser.add_argument('specs', nargs='+', metavar='OUTPUT,SEED,ROUNDS,DEADLINE_SECONDS')
    args = parser.parse_args()
    e = Engine()
    try:
        for spec in args.specs:
            path, seed, n, deadline = spec.split(',')
            try:
                train(e, path, int(seed), int(n), float(deadline))
            except Exception:
                log(P(path)/'failed_requests.jsonl', context=e.context, trace=traceback.format_exc(), usage=e.usage)
                raise
    finally:
        e.close()


if __name__ == "__main__":
    main()
