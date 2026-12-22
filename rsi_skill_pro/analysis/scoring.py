"""Rebuild the 24 Mastermind group choices directly from the saved log probabilities."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from statistics import fmean


def need(ok, label):
    if not ok:
        raise ValueError(label)


def extract(root):
    """Retain task IDs only as opaque strings, and hash the public states."""
    for folder in ['trainM1', 'trainM2']:
        with (root/folder/'rounds.jsonl').open(encoding='utf8') as fp:
            baseline = {z['iteration']: z['baseline'] for z in map(json.loads, fp)}
        with (root/folder/'events.jsonl').open(encoding='utf8') as fp:
            for x in map(json.loads, fp):
                it = x['context']['iteration']
                if x['kind'] != 'candidate' or not x['valid'] or it not in baseline:
                    continue
                vals = []
                for v in x['validation']:
                    row = {k: v[k] for k in ('episode_id', 'step_id', 'skill_id', 'action', 'reward',
                                              'old_logprob', 'new_logprob', 'advantage', 'objective')}
                    row['state_sha'] = hashlib.sha256(v['state'].encode()).hexdigest()
                    vals.append(row)
                yield dict(folder=folder, iteration=it, baseline=baseline[it], parent=x['parent_id'],
                           index=x['candidate_index'], sid=x['skill_id'], values=vals)


def check_groups(root, data, original=None):
    with gzip.open(root/'data/candidates.json.gz', 'rt', encoding='utf8') as f:
        sample = json.load(f)
    if original is not None:
        need(sample == list(extract(original)), 'Training log mismatch')
    groups = defaultdict(list)
    for x in sample:
        groups[x['folder'], str(x['iteration']), x['parent']].append(x)
    with (root/'data/mastermind/groups.csv').open(encoding='utf-8-sig') as f:
        table = list(csv.DictReader(f))
    need(len(table) == len(groups) == 24 and len(sample) == 72, 'candidate counts')
    seen = set()
    choices = defaultdict(set)
    changes = Counter()
    for rec in table:
        key = (rec['folder'], rec['iteration'], rec['parent'])
        need(key not in seen, 'duplicate group')
        seen.add(key)
        tag = key[0][-2:] + 'r' + key[1]
        cs = groups[key]
        need([c['index'] for c in cs] == [0, 1, 2], 'candidate order')
        ref = cs[0]['values']
        counts = Counter(v['episode_id'] for v in ref)
        mask = [i for i, v in enumerate(ref) if v['skill_id'] == key[2]]
        pairs = {(ref[i]['state_sha'], ref[i]['action']) for i in mask}
        need(len(counts) == 6 and len(ref) == int(rec['n']) and len(mask) == int(rec['matched'])
             and len(pairs) == int(rec['unique_state_action']), 'scope')
        focus = tag in ('M1r3', 'M2r6') and key[2].startswith('StrategicPlanning@')
        if focus:
            need(len(pairs) == 1 and len(mask) == 6 and
                 all(ref[i]['step_id'] == 1 and ref[i]['action'] == '[1 2 3 4]' for i in mask), 'support')
        scores = {'full': [], 'matched': []}
        for c in cs:
            vals = []
            need(len(c['values']) == len(ref), 'request count')
            for i, v in enumerate(c['values']):
                need(all(v[k] == ref[i][k] for k in v if k not in ('objective', 'new_logprob')), 'inputs')
                a = (v['reward'] - c['baseline']) / counts[v['episode_id']]
                r = math.exp(max(-10, min(10, v['new_logprob'] - v['old_logprob'])))
                val = min(r * a, max(0.8, min(1.2, r)) * a)
                need(abs(a - v['advantage']) < 1e-8 and
                     math.isclose(val, v['objective'], rel_tol=5e-6, abs_tol=2e-7), 'score')
                if focus and i in mask:
                    need(0.8 <= r <= 1.2, 'clipping on the opening moves')
                vals.append(val)
            scores['full'].append(fmean(vals))
            scores['matched'].append(fmean(vals[i] for i in mask))
        for mode, vals in scores.items():
            win = vals.index(max(vals))
            sid = cs[win]['sid']
            need(sid == rec[mode+'_winner'] and (max(vals) > 0) == bool(int(rec[mode+'_accept']))
                 and abs(max(vals)-float(rec[mode+'_J'])) < 1e-8, 'gate result')
            if max(vals) > 0:
                choices[tag+'_'+mode].add(sid)
        a, b = scores['full'], scores['matched']
        decision = 'same'
        if (max(a) > 0) != (max(b) > 0):
            decision = 'add' if max(b) > 0 else 'drop'
        elif max(a) > 0 and a.index(max(a)) != b.index(max(b)):
            decision = 'switch'
        need(rec['decision'] == decision, 'change category')
        changes[decision] += 1
    need(changes == {'same': 17, 'add': 6, 'switch': 1}, 'decision counts')
    for arm, config in data['arms'].items():
        if arm.startswith('M'):
            need(choices[arm] == set(config['selected']), 'Training selections vs evaluation library')
    print('24 groups / 72 candidates. Decisions:', dict(changes))
    print('M1r3 and M2r6 planning: 6 matched rows each, 1 state-action each, no ratio clipped.')
