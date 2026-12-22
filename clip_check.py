"""Candidate-level sensitivity only. No new episodes, training or model calls."""
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def score(c, mode):
    values, hits = [], 0
    for v in c['values']:
        own = v['skill_id'] == c['parent']
        if mode.startswith('matched') and not own:
            continue
        hi = 1.28 if mode.endswith('128') or (mode == 'adaptive' and own) else 1.20
        adv = v['advantage']
        ratio = math.exp(max(-10, min(10, v['new_logprob'] - v['old_logprob'])))
        values.append(min(adv * ratio, adv * max(0.8, min(hi, ratio))))
        hits += int(adv > 0 and ratio > hi)
    return fmean(values), hits


def decision(group, mode):
    stats = [score(c, mode) for c in group]
    vals = [s[0] for s in stats]
    winner = vals.index(max(vals))
    accept = max(vals) > 0
    return winner, accept, winner if accept else None, vals, sum(s[1] for s in stats)


def compute(folder):
    groups = defaultdict(list)
    with gzip.open(folder/'data/gates.json.gz', 'rt', encoding='utf8') as f:
        for c in json.load(f):
            groups[c['folder'], c['iteration'], c['parent']].append(c)
    out = []
    for base, mode in [('full120', 'full128'), ('full120', 'adaptive'),
                       ('matched120', 'matched128'), ('full120', 'matched120')]:
        stats = dict(base=base, variant=mode, groups=len(groups), candidates=0,
                     changed_scores=0, changed_top=0, changed_acceptance=0, changed_decision=0,
                     upper_hits_before=0, upper_hits_after=0)
        for group in groups.values():
            p = decision(group, base)
            q = decision(group, mode)
            stats['candidates'] += len(group)
            stats['changed_scores'] += sum(abs(u - v) > 1e-12 for u, v in zip(p[3], q[3]))
            stats['changed_top'] += int(p[0] != q[0])
            stats['changed_acceptance'] += int(p[1] != q[1])
            stats['changed_decision'] += int(p[2] != q[2])
            stats['upper_hits_before'] += p[4]
            stats['upper_hits_after'] += q[4]
        out.append(stats)
    return out


if __name__ == '__main__':
    print(json.dumps(compute(ROOT), indent=2))
