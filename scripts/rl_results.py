"""Turn rl_eval.py outputs into the tables for the slides, the report and the run log.

    python scripts/rl_results.py outputs/rl-eval-*            # prints Markdown
    python scripts/rl_results.py outputs/rl-eval-* --markdown docs/rl-results.md --json outputs/rl-results.json

Each argument is a folder written by rl_eval.py (summary.json inside). Runs are told apart by the checkpoint's run
folder (logs/rsl_rl/strum_fret/<run>/model_N.pt); several seeds of one setup are averaged, with the spread between
seeds (sample standard deviation) shown as +-. Every chord change is joined with its structure from
manifests/rl_split_v2.json (fingers kept, moving, lifted; arm move yes or no), which gives:

  * overall score per split, per seed and averaged;
  * by arm move (the factor that decides the scripted player's timing in songs);
  * by number of moving fingers;
  * matched controls: for dev and held-out, the training changes of the same structure groups, weighted like the
    split they are compared with, so a gap measures generalisation and not a harder mix;
  * the hardest changes and the score by target chord.

Scores: sound (sound rule, main score; outputs of rl_eval.py from 2026-11-30 on), held and clean (strict rule),
ready within each song window (sound rule). Older outputs without the sound fields still work.

Uncertainty, following the reporting advice in the dexterous-manipulation survey (arXiv 2610.33486): the per-seed
rows give the range over seeds (three seeds are a range, not an interval); "95% CI" is a bootstrap interval over
chord changes (2000 resamples of the changes, seeds averaged per change), for the main score; each change in the
hardest-changes table gets a Wilson interval over its pooled rollouts.
Needs only the standard library.
"""
import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'manifests/rl_split_v2.json'
SCORES = (('sound_held', 'sound'), ('held', 'held'), ('clean', 'clean'))


def load(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    pairs = summary.get('pairs')
    if pairs is None:                       # summary without per-change rows: read results.csv
        with (folder / 'results.csv').open() as f:
            pairs = list(csv.DictReader(f))
    for p in pairs:
        for key in ('held', 'clean', 'sound_held', 'median_ready_s', 'median_time_to_chord_s'):
            if key in p and p[key] not in (None, ''):
                p[key] = float(p[key])
            elif key in p:
                p[key] = None
        if isinstance(p.get('ready_within'), str):
            p['ready_within'] = json.loads(p['ready_within'])
    match = re.search(r'strum_fret[/\\]([^/\\]+)[/\\]model_(\d+)', summary['checkpoint'])
    run = match.group(1) if match else Path(summary['checkpoint']).parent.name
    seed = re.search(r's(\d+)$', run)
    setup = re.sub(r'-s\d+$', '', run.split('_', 2)[-1])
    if any(summary.get('shift_mm') or []):          # hidden instrument shift: a separate condition
        setup += ' shift ' + ' '.join(f'{v:g}' for v in summary['shift_mm']) + ' mm'
    if summary.get('deadline_ms') is not None:        # v3-timing evaluated at one told deadline
        setup += f" deadline {summary['deadline_ms']:g} ms"
    if summary.get('physics_dt'):                   # physics step changed from training (two-hand scene: 2 ms)
        setup += f" dt {summary['physics_dt'] * 1000:g} ms"
    return {'folder': str(folder), 'run': run, 'iteration': int(match.group(2)) if match else None,
            'setup': setup, 'seed': seed.group(1) if seed else run,
            'split': summary['split'], 'summary': summary, 'pairs': pairs}


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def spread(values):
    values = [v for v in values if v is not None]
    return statistics.stdev(values) if len(values) > 1 else None


def fmt(m, s=None, pct=True):
    if m is None:
        return 'n/a'
    text = f'{m * 100:.1f}%' if pct else f'{m:.3f}'
    return text + (f' ± {s * 100:.1f}' if s is not None and pct else f' ± {s:.3f}' if s is not None else '')


def score(pairs, key, weights=None):
    """Mean of a per-change score; weights: {(source, target): weight}."""
    rows = [(p[key], 1. if weights is None else weights.get((p['source'], p['target']), 0.)) for p in pairs
            if p.get(key) is not None]
    total = sum(w for _, w in rows)
    return sum(v * w for v, w in rows) / total if total else None


def ready(pairs, window):
    values = [p['ready_within'].get(window) for p in pairs if isinstance(p.get('ready_within'), dict)]
    return mean(values)


def aggregate(evals, select=lambda p: True, weights=None):
    """{score: (mean over seeds, spread over seeds, per-seed list)} for the changes selected."""
    out = {}
    for key, name in SCORES:
        per_seed = [score([p for p in e['pairs'] if select(p)], key, weights) for e in evals]
        out[name] = (mean(per_seed), spread(per_seed), per_seed)
    windows = sorted({w for e in evals for p in e['pairs'] if isinstance(p.get('ready_within'), dict)
                      for w in p['ready_within']}, key=float)
    for w in windows:
        per_seed = [ready([p for p in e['pairs'] if select(p)], w) for e in evals]
        out['ready ' + w] = (mean(per_seed), spread(per_seed), per_seed)
    out['changes'] = len([p for p in evals[0]['pairs'] if select(p)]) if evals else 0
    main = 'sound_held' if any(p.get('sound_held') is not None for e in evals for p in e['pairs']) else 'held'
    out['ci'] = {'score': 'sound' if main == 'sound_held' else 'held',
                 'interval': bootstrap_ci(evals, select, main, weights)}
    return out


def bootstrap_ci(evals, select, key, weights=None, resamples=2000, seed=0):
    """95% interval of the (weighted) mean of a per-change score, resampling chord changes; seeds averaged per change."""
    per_change = defaultdict(list)
    for e in evals:
        for p in e['pairs']:
            if select(p) and p.get(key) is not None:
                per_change[(p['source'], p['target'])].append(p[key])
    items = [(sum(v) / len(v), 1. if weights is None else weights.get(c, 0.)) for c, v in per_change.items()]
    items = [(v, w) for v, w in items if w > 0]
    if len(items) < 2:
        return None
    rng, means = random.Random(seed), []
    for _ in range(resamples):
        draw = [items[rng.randrange(len(items))] for _ in items]
        total = sum(w for _, w in draw)
        means.append(sum(v * w for v, w in draw) / total)
    means.sort()
    return means[int(.025 * resamples)], means[int(.975 * resamples) - 1]


def wilson(successes, n, z=1.96):
    """95% Wilson interval for a rate."""
    if not n:
        return None
    rate = successes / n
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0., centre - half), min(1., centre + half)


def fmt_ci(ci):
    return 'n/a' if ci is None else f'[{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]'


def table(rows, header):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--markdown', type=Path)
    parser.add_argument('--json', type=Path)
    a = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    structure = {(c['source'], c['target']): c for c in manifest['changes']}
    evals = [load(f) for f in a.folders if (f / 'summary.json').exists()]
    for e in evals:
        for p in e['pairs']:
            p.update({k: structure[(p['source'], p['target'])][k] for k in ('kept', 'moving', 'lifted', 'arm_move')})
    latest = {}                                      # one evaluation per (setup, split, seed): the latest job wins
    for e in sorted(evals, key=lambda e: [int(x) for x in re.findall(r'\d+', Path(e['folder']).name)] or [0]):
        key = (e['setup'], e['split'], e['seed'])
        if key in latest:
            print(f"note: {latest[key]['folder']} replaced by the later {e['folder']}", file=sys.stderr)
        latest[key] = e
    evals = list(latest.values())
    groups = defaultdict(list)                       # (setup, split) -> evals, one per seed
    for e in evals:
        groups[(e['setup'], e['split'])].append(e)
    windows = manifest_windows(evals)
    out, md = {'manifest': str(MANIFEST.relative_to(ROOT)), 'windows_s': windows, 'groups': {}}, []
    md.append(f'# RL results\n\nMade by `scripts/rl_results.py` from {len(evals)} evaluation folders. '
              'Scores are shares of rollouts; ± is the spread between seeds (sample standard deviation); '
              '95% CI is a bootstrap interval over chord changes for the main score. '
              '**sound**: sound rule, main score; **held** and **clean**: strict rule; **ready ≤ w**: sounds right '
              'and stays right within w seconds of the change (one policy step, 20 ms, resolution).\n')
    if windows:
        md.append('Song windows: ' + '; '.join(f'{w} s = {name}' for w, name in windows.items()) + '.\n')
    for (setup, split), runs in sorted(groups.items()):
        runs.sort(key=lambda e: e['seed'])
        key = f'{setup}/{split}'
        g = out['groups'][key] = {'setup': setup, 'split': split, 'seeds': [e['seed'] for e in runs],
                                  'runs': [e['run'] for e in runs], 'folders': [e['folder'] for e in runs]}
        cols = ['sound', 'held', 'clean'] + [k for k in aggregate(runs) if k.startswith('ready ')]
        main_key = 'sound_held' if any(p.get('sound_held') is not None for e in runs for p in e['pairs']) else 'held'
        main_name = 'sound' if main_key == 'sound_held' else 'held'
        head = ['', 'changes'] + [c.replace('ready ', 'ready ≤ ') for c in cols] + [f'{main_name} 95% CI']

        def line(label, agg, ci=True):
            return ([label, agg['changes']] + [fmt(*agg.get(c, (None, None))[:2]) for c in cols]
                    + [fmt_ci(agg['ci']['interval']) if ci else ''])

        md.append(f'## {setup}, {split} split ({len(runs)} seed{"s" * (len(runs) > 1)}: '
                  f'{", ".join(e["seed"] for e in runs)})\n')
        overall = aggregate(runs)
        g['overall'] = overall
        rows = [line(f'seed {e["seed"]}', aggregate([e]), ci=False) for e in runs] + [line('**mean**', overall)]
        md.append(table(rows, head) + '\n')

        g['by_arm_move'] = {str(v): aggregate(runs, lambda p, v=v: p['arm_move'] == v) for v in (False, True)}
        md.append('**By arm move** (the forearm or wrist placement changes between the two chords):\n')
        md.append(table([line('arm moves' if v == 'True' else 'no arm move', agg)
                         for v, agg in g['by_arm_move'].items()], head) + '\n')

        moving = sorted({p['moving'] for p in runs[0]['pairs']})
        g['by_moving'] = {str(m): aggregate(runs, lambda p, m=m: p['moving'] == m) for m in moving}
        md.append('**By number of fingers that move or land:**\n')
        md.append(table([line(f'{m} moving', agg) for m, agg in g['by_moving'].items()], head) + '\n')

        if split != 'train' and (setup, 'train') in groups:
            # Matched control: training changes in the same structure groups, each group weighted by its share here.
            counts = defaultdict(int)
            for p in runs[0]['pairs']:
                counts[(p['kept'], p['moving'], p['lifted'], p['arm_move'])] += 1
            train = sorted(groups[(setup, 'train')], key=lambda e: e['seed'])
            members = defaultdict(list)
            for p in train[0]['pairs']:
                members[(p['kept'], p['moving'], p['lifted'], p['arm_move'])].append((p['source'], p['target']))
            weights = {pair: counts[k] / len(members[k]) for k in counts for pair in members[k]}
            matched = aggregate(train, weights=weights)
            matched['changes'] = sum(len(members[k]) for k in counts)
            g['matched_train'] = matched
            md.append(f'**Against matched training changes** (same structure groups, weighted like the {split} '
                      'changes; seeds of the training-split evaluation):\n')
            md.append(table([line(f'{split}', overall), line('matched train', matched)], head) + '\n')

        per_change = defaultdict(list)
        for e in runs:
            for p in e['pairs']:
                per_change[(p['source'], p['target'])].append(p)
        ranked = sorted(per_change.items(), key=lambda kv: mean([p.get(main_key) for p in kv[1]]) or 0.)
        g['changes'] = [{'source': s, 'target': t, 'arm_move': ps[0]['arm_move'], 'moving': ps[0]['moving'],
                         **{name: mean([p.get(k) for p in ps]) for k, name in SCORES},
                         'median_ready_s': mean([p.get('median_ready_s') for p in ps]),
                         'median_time_to_chord_s': mean([p.get('median_time_to_chord_s') for p in ps]),
                         'wilson': wilson(sum((p.get(main_key) or 0.) * int(p.get('rollouts') or 0) for p in ps),
                                          sum(int(p.get('rollouts') or 0) for p in ps))}
                        for (s, t), ps in ranked]
        md.append(f'**Hardest changes** (by {"sound" if main_key == "sound_held" else "held"}, mean over seeds):\n')
        md.append(table([[f'{c["source"]} → {c["target"]}', 'yes' if c['arm_move'] else 'no', c['moving'],
                          fmt(c['sound']), fmt(c['held']), fmt(c['clean']), fmt_ci(c['wilson']),
                          'n/a' if c['median_ready_s'] is None else f'{c["median_ready_s"]:.2f} s']
                         for c in g['changes'][:10]],
                        ['change', 'arm move', 'moving', 'sound', 'held', 'clean', f'{main_name} 95% CI (Wilson)',
                         'median ready']) + '\n')

        targets = sorted({p['target'] for p in runs[0]['pairs']})
        g['by_target'] = {t: aggregate(runs, lambda p, t=t: p['target'] == t) for t in targets}
        md.append('**By target chord:**\n')
        md.append(table([line(t, agg) for t, agg in sorted(g['by_target'].items(),
                                                           key=lambda kv: kv[1]['sound'][0] or kv[1]['held'][0] or 0)],
                        head) + '\n')

    text = '\n'.join(md)
    if a.markdown:
        a.markdown.write_text(text, encoding='utf-8')
        print('Saved', a.markdown)
    else:
        sys.stdout.reconfigure(encoding='utf-8')     # the Windows console defaults to cp1252
        print(text)
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + '\n')
        print('Saved', a.json)


def manifest_windows(evals):
    for e in evals:
        if 'windows_s' in e['summary']:
            return e['summary']['windows_s']
    return {}


if __name__ == '__main__':
    main()
