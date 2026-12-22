"""Print two decisions from the paired event logs without loading the model."""
import argparse
from difflib import unified_diff
import gzip
import json

from rsi_skill_pro import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round', choices=['M1r3', 'M1r5', 'M1r6', 'M1r7', 'M2r5', 'M2r6'], default='M2r5')
    parser.add_argument('--seed', type=int, default=971094)
    parser.add_argument('--step', type=int, default=10)
    parser.add_argument('--prompt', action='store_true', help='Print both complete decision prompts')
    args = parser.parse_args()
    with gzip.open(ROOT/'data/trajectories.json.gz', 'rt', encoding='utf8') as f:
        data = json.load(f)

    pairs = []
    for mode in ('full', 'matched'):
        name = args.round + '_' + mode
        episode = next((x for x in data['episodes'] if x['arm'] == name and x['seed'] == args.seed), None)
        if not episode:
            parser.error('Not a test seed. See results/cases.csv')
        seq = [s for s in data['steps'] if s['id'] == episode['case_id'] and s['arm'] == name]
        if not 1 <= args.step <= len(seq):
            parser.error(f'{name} ended after step {len(seq)}')
        cur = seq[args.step-1]
        print(name, 'reward', episode['reward'], 'solved', bool(episode['success']))
        print('  opening', seq[0]['skill'], seq[0]['action'], seq[0]['feedback'].strip())
        print('  at step', args.step, 'stop', cur['stop'], 'selected', cur['skill'], 'age', cur['age'], 'action', cur['action'])
        for kind in ['controller', 'route']:
            if kind in cur:
                event = cur[kind]
                print(' ', kind, event['req'], event.get('raw', event.get('choice')))
                if args.prompt:
                    print(event['prompt'])
        pairs.append((seq[:args.step-1], cur))
    (a, left), (b, right) = pairs
    print('Identical previous skills, actions, feedback:',
          all(all(x[k] == y[k] for k in ('skill', 'action', 'feedback')) for x, y in zip(a, b)))
    for kind in ['controller', 'route']:
        if kind in left and kind in right:
            print(*unified_diff(left[kind]['prompt'].splitlines(), right[kind]['prompt'].splitlines(),
                                fromfile='full/'+kind, tofile='matched/'+kind, lineterm='', n=0), sep='\n')


if __name__ == "__main__":
    main()
