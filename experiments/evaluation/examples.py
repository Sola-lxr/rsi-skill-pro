"""After scoring, choose two transparent illustrations, never filter the estimates."""
from experiments.evaluation.compare import *
import re


def main():
    assert obj(P('verification.json'))['status']=='PASS'
    p=rows(P('first_divergences.csv'))
    diff=[x for x in p if int(x['first_action'])]
    main=[x for x in diff if x['contrast'] in TAGS]
    other=[x for x in diff if x['contrast']=='policy_steps']
    def pick(pool,prior=None):
     if prior:
      unique=[x for x in pool if x['case_id']!=prior['case_id']]
      if unique:pool=unique
      opp=[x for x in pool if float(prior['delta'])*float(x['delta'])<0]
      if opp:return opp[0]
     return next((x for x in pool if float(x['delta'])!=0),pool[0])
    z=[]
    if diff:
     z.append(pick(main or diff))
     rem=[x for x in diff if x!=z[0]]
     if rem:z.append(pick([x for x in other if x in rem] or rem,z[0]))
    s=defaultdict(list)
    for d in lines(P('runtime/steps.jsonl')):s[d['cid'],d['context']['arm']].append(d)
    games={(g['case_id'],g['arm']):g for g in lines(P('runtime/games.jsonl'))}
    def line(r):
     if r is None:return '— | — | —'
     m=re.search(r'Feedback: (\d+) black peg\(s\), (\d+) white peg\(s\)',r['feedback'])
     fb='无效' if r['invalid'] else f'{m[1]} 黑 {m[2]} 白' if m else '通关'
     if r['done']:fb+='，终局'
     ident=r['sid'].split(':')[-1][:8] if r['sid'] else '无'
     return f"{r['action']} {fb} | {ident} | {r['req']}"
    print('# 两例首次分歧\n')
    print('说明性选例。按锁定题序和轮次顺序，先取主比较中首个动作和奖励都改变的例子。另取正文对照，优先不同题和反向结果。如无相应样本则按可用顺序补入。完整统计包含所有题。下表 ID 为稳定技能指纹前八位，编号对应 run01/runtime/calls.jsonl 的行号。\n')
    for i,x in enumerate(z,1):
     print(f"## {i}　{x['contrast']} · 环境种子 {x['seed']}\n")
     c=x['case_id'];l=x['left'];r=x['right']
     print(f"第 {x['first_action']} 步首次提交不同动作。此前两组公开历史一致。左侧执行 {x['left_id'] or '无技能'}，右侧执行 {x['right_id'] or '无技能'}。\n")
     for arm in [l,r]:
      g=games[c,arm]
      print(f"- {arm}，奖励 {g['reward']:.3f}，{g['steps']} 步。环境记录为“{g['reason']}”。")
     print(f"\n| 步 | {l} | 技能 | 请求 | {r} | 技能 | 请求 |\n|---|---|---|---|---|---|---|")
     from itertools import zip_longest
     for j,(a,b) in enumerate(zip_longest(s[c,l],s[c,r]),1):
      num=f'**{j}**' if str(j)==x['first_action'] else j
      print(f"| {num} | {line(a)} | {line(b)} |")
     print()
    save(P('examples.json'),z)


if __name__ == "__main__":
    main()
