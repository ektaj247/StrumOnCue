"""Every results table for the five levels, from whatever evaluations exist, each checked against its prediction.

    python scripts/rl_morning.py                       # prints Markdown
    python scripts/rl_morning.py --markdown outputs/rl-morning.md

Reads outputs/rl-eval-*/ (fretting, scripts/rl_eval.py), outputs/rl-strum-eval-*/ (strumming, rl_strum_eval.py) and
outputs/rl-song-*/ (songs, rl_song.py) and outputs/rl-strum-report/ (rl_strum_report.py). A setup is the checkpoint's run name without its seed (v3-assign-s42 ->
v3-assign), plus the hidden shift or told deadline it was evaluated with. One evaluation per (setup, split, seed): the
newest folder wins. Means are over seeds, ± is the spread between seeds; [a, b] is a bootstrap interval over chord
changes (2000 resamples, seeds averaged per change). Predictions: docs/experiment-plan-v3.md.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rl_results import fmt, fmt_ci, load, mean, spread, table  # noqa: E402

CHORD_OUT = ('Em7', 'Csus4', 'G', 'Dm')
SONGS = ('riptide', 'viva-la-vida', 'fly-me-to-the-moon', 'stand-by-me')


def newest(folders):
    return sorted(folders, key=lambda f: f.stat().st_mtime)


def fretting():
    """{(setup, split): {seed: eval}} with each change joined to its structure (arm move etc.)."""
    structure = {(c['source'], c['target']): c for c in json.loads((ROOT / 'manifests/rl_split_v2.json').read_text())['changes']}
    out = defaultdict(dict)
    for f in newest(ROOT.glob('outputs/rl-eval-*')):
        if not (f / 'summary.json').exists():
            continue
        e = load(f)
        for p in e['pairs']:
            p.update({k: structure[(p['source'], p['target'])][k] for k in ('moving', 'arm_move')})
        out[(e['setup'], e['split'])][e['seed']] = e
    return out


def per_seed(evals, key, select=lambda p: True):
    """Per-seed mean of a per-change score ('sound_held' or 'ready 0.177')."""
    values = []
    for e in evals:
        if key.startswith('ready '):
            v = [p['ready_within'].get(key[6:]) for p in e['pairs'] if select(p) and isinstance(p.get('ready_within'), dict)]
        else:
            v = [p.get(key) for p in e['pairs'] if select(p)]
        values.append(mean(v))
    return values


def per_change(evals, key, select=lambda p: True):
    rows = defaultdict(list)
    for e in evals:
        for p in e['pairs']:
            if not select(p):
                continue
            v = p['ready_within'].get(key[6:]) if key.startswith('ready ') else p.get(key)
            if v is not None:
                rows[(p['source'], p['target'])].append(v)
    return {c: sum(v) / len(v) for c, v in rows.items()}


def boot(values, resamples=2000, seed=0):
    if len(values) < 2:
        return None
    rng, means = random.Random(seed), []
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(len(values))] for _ in values) / len(values))
    means.sort()
    return means[int(.025 * resamples)], means[int(.975 * resamples) - 1]


def cell(evals, key='sound_held', select=lambda p: True, ci=True):
    if not evals:
        return 'n/a'
    s = per_seed(evals, key, select)
    text = fmt(mean(s), spread(s))
    if ci and mean(s) is not None:
        text += ' ' + fmt_ci(boot(list(per_change(evals, key, select).values())))
    return text


def paired(a, b, key='sound_held', select=lambda p: True):
    """Mean difference a - b over the changes both have, with a bootstrap interval; None if either is missing."""
    if not a or not b:
        return None, None
    ca, cb = per_change(a, key, select), per_change(b, key, select)
    d = [ca[c] - cb[c] for c in ca if c in cb]
    return (sum(d) / len(d) if d else None), boot(d)


def fmt_diff(d, ci):
    if d is None:
        return 'n/a'
    return f'{d * 100:+.1f}' + (f' [{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]' if ci else '')


def verdict(ok):
    return 'n/a (not yet run)' if ok is None else '**held**' if ok else '**failed**'


def level1(F, md):
    md.append('## Level 1: new changes between practised chords (fretting)\n')
    setups = sorted({s for s, sp in F if ' ' not in s and sp in ('train', 'dev', 'heldout') and s.startswith('v')},
                    key=lambda s: (s != 'v2', s))
    rows = []
    for s in setups:
        row = [s] + [cell(list(F.get((s, sp), {}).values())) for sp in ('train', 'dev', 'heldout')]
        for sp in ('dev', 'heldout'):
            d, ci = paired(list(F.get((s, sp), {}).values()), list(F.get(('v2', sp), {}).values()))
            row.append('' if s == 'v2' else fmt_diff(d, ci))
        rows.append(row)
    md.append(table(rows, ['setup', 'train sound', 'dev sound', 'held-out sound', 'dev vs v2', 'held-out vs v2']) + '\n')
    md.append('Sound: the sound rule, share of rollouts. "vs v2": paired difference in points over the same changes.\n')
    for sp in ('dev', 'heldout'):
        rows = []
        for s in setups:
            ev = list(F.get((s, sp), {}).values())
            if ev:
                rows.append([s] + [cell(ev, select=lambda p, v=v: p['arm_move'] == v, ci=False) for v in (False, True)]
                            + [cell(ev, 'ready 0.221', ci=False)])
        if rows:
            md.append(f'**{sp}, by arm move:**\n')
            md.append(table(rows, ['setup', 'no arm move', 'arm moves', 'ready ≤ 221 ms']) + '\n')


def level2(F, md):
    md.append('## Level 2: chords never practised (Em7, Csus4, G, Dm)\n')
    full = list(F.get(('v3-assign+posture', 'chordout'), {}).values())
    out = list(F.get(('v3-assign+posture+chordout', 'chordout'), {}).values())
    rows, ok = [], []
    for chord in ('all',) + CHORD_OUT:
        def into(p, c=chord):
            return c == 'all' or p['target'] == c

        def outof(p, c=chord):
            return c != 'all' and p['source'] == c
        a, b = cell(full, select=into), cell(out, select=into)
        d, ci = paired(out, full, select=into)
        rows.append([f'into {chord}' if chord != 'all' else 'every chordout change', a, b, fmt_diff(d, ci)])
        if chord != 'all':
            rows.append([f'out of {chord}', cell(full, select=outof), cell(out, select=outof),
                         fmt_diff(*paired(out, full, select=outof))])
            if d is not None:
                ok.append(d > -.15)
    md.append(table(rows, ['changes', 'v3-full (saw them)', 'trained without them', 'difference']) + '\n')
    md.append(f'Prediction (each of the 4 chords within 15 points of v3-full, changes into it): '
              f'{verdict(all(ok) if len(ok) == 4 else None)}\n')


def level3(F, md):
    md.append('## Level 3: change × told deadline (fretting)\n')
    parent = list(F.get(('v3-assign', 'dev'), {}).values())
    control = list(F.get(('v3-assign-cont', 'dev'), {}).values())
    rows, t1, t2, t3 = [], [], [], []
    for ms in (114, 144, 177, 221, 260, 435):
        key = f'ready 0.{ms:03d}'
        timing = list(F.get((f'v3-assign+timing deadline {ms} ms', 'dev'), {}).values())
        dp, cip = paired(timing, parent, key)
        dc, cic = paired(timing, control, key)
        rows.append([f'{ms} ms', cell(parent, key, ci=False), cell(control, key, ci=False), cell(timing, key, ci=False),
                     fmt_diff(dp, cip), fmt_diff(dc, cic)])
        if ms in (177, 221, 260) and dp is not None and dc is not None:
            t1.append(dp >= .10 and dc >= .10)
        if ms == 114 and timing and parent:
            arm = lambda p: p['arm_move']
            t2 = [mean(per_seed(timing, key, arm)) < .10, mean(per_seed(parent, key, arm)) < .10]
            rows.append(['114 ms, arm moves', cell(parent, key, arm, False), cell(control, key, arm, False),
                         cell(timing, key, arm, False), '', ''])
        if timing:
            t3.append(paired(timing, parent)[0])
    md.append(table(rows, ['told deadline', 'parent v3-assign', 'control (+1000 it.)', 'v3-assign+timing',
                           'timing − parent', 'timing − control']) + '\n')
    md.append('Ready within the deadline (sound rule), dev. The parent and the control never see a deadline.\n')
    md.append(f'- T1 (+10 points over parent and control at 177, 221 and 260 ms): {verdict(all(t1) if len(t1) == 3 else None)}')
    md.append(f'- T2 (114 ms, arm-moving changes below 10% for both): {verdict(all(t2) if t2 else None)}')
    t3m = mean([d for d in t3 if d is not None])
    md.append(f'- T3 (sound within 5 points of the parent): {verdict(None if t3m is None else abs(t3m) <= .05)}'
              + ('' if t3m is None else f' (mean over deadlines {t3m * 100:+.1f})') + '\n')


def level_shift(F, md):
    shifts = sorted({re.search(r' shift (.*) mm', s).group(1) for s, sp in F if ' shift ' in s and sp == 'dev'})
    if not shifts:
        return
    md.append('## Hidden shift (exploratory), dev sound\n')
    setups = ('v2', 'v3-touch', 'v3-shift', 'v3-touch+shift')
    rows = [[s, cell(list(F.get((s, 'dev'), {}).values()), ci=False)]
            + [cell(list(F.get((f'{s} shift {m} mm', 'dev'), {}).values()), ci=False) for m in shifts] for s in setups]
    md.append(table(rows, ['setup', 'none'] + [f'{m} mm' for m in shifts]) + '\n')
    md.append('Shift "x y z" in mm: y across the strings, z off the fretboard.\n')


def level4(md):
    md.append('## Level 4: strumming (rhythm × tempo)\n')
    S = defaultdict(dict)
    for f in newest([*ROOT.glob('outputs/rl-strum-eval-*'), *ROOT.glob('outputs/rl-strum-report/*/*')]):
        if (f / 'summary.json').exists():
            s = json.loads((f / 'summary.json').read_text())
            seed = re.search(r's(\d+)[/\\]model', s['checkpoint'])
            shift = ' '.join(f'{v:g}' for v in s.get('shift_mm') or []) if any(s.get('shift_mm') or []) else ''
            S[(s['variant'], s['split'], shift)][seed.group(1) if seed else f.name] = s
    if not S:
        md.append('No strumming evaluations yet.\n')
        return

    def c(rows, key, pct=False):
        v = [r[key] for r in rows if r.get(key) is not None]
        if not v:
            return 'n/a'
        m, sd = mean(v), spread(v)
        return (f'{m * 100:.1f}%' if pct else f'{m:.3f}') + ('' if sd is None else f' ± {sd * 100:.1f}' if pct else f' ± {sd:.3f}')
    rows = []
    for (variant, split, shift), runs in sorted(S.items()):
        r = list(runs.values())
        rows.append([variant, split, shift or 'none', len(r), c(r, 'note_f1'), c(r, 'hit_rate', True),
                     c(r, 'mute_success', True), c(r, 'onset_error_ms')])
    md.append(table(rows, ['variant', 'split', 'shift mm', 'seeds', 'note F1', 'notes hit', 'mutes', 'onset error ms']) + '\n')
    f1 = lambda v, sp, sh='': mean([r['note_f1'] for r in S.get((v, sp, sh), {}).values()])
    for v in sorted({k[0] for k in S}):
        tr = S.get((v, 'train', ''), {})
        if tr:
            r = list(tr.values())
            ok = mean([x['note_f1'] for x in r]) >= .95 and (mean([x['mute_success'] for x in r if x['mute_success'] is not None]) or 0) >= .9 \
                and mean([x['onset_error_ms'] for x in r]) <= 15
            md.append(f'- S1 {v} (train F1 ≥ 0.95, mutes ≥ 90%, onset ≤ 15 ms): {verdict(ok)}')
        for sp, lim in (('heldout-pair', .05), ('heldout-tempo', None)):
            if f1(v, sp) is not None and f1(v, 'train') is not None:
                md.append(f'- {"S2" if sp == "heldout-pair" else "S3"} {v} ({sp} vs train): '
                          f'{(f1(v, sp) - f1(v, "train")) * 100:+.1f} F1 points'
                          + (f', {verdict(f1(v, sp) - f1(v, "train") >= -lim)}' if lim else ' (see the tempo split rows)'))
    if f1('strum', 'train') is not None:
        md.append(f'- S5 (strum from scratch reaches train F1 ≥ 0.5): {verdict(f1("strum", "train") >= .5)}')
    md.append('')


def level5(md):
    md.append('## Level 5: songs (first 8 bars; scripted strummer unless named)\n')
    G = defaultdict(list)
    for f in ROOT.glob('outputs/rl-song-*'):
        if (f / 'summary.json').exists():
            s = json.loads((f / 'summary.json').read_text())
            fret = re.sub(r'-s\d+$', '', Path(s['fret']).parent.name) if s['fret'] != 'scripted' else 'scripted'
            strum = 'scripted' if s['strum'] == 'scripted' else s.get('strum_variant', 'learned')
            G[(fret, strum, s['song'], s['cycles'])].append(s)
    if not G:
        md.append('No song runs yet.\n')
        return

    def rng(v):
        v = [x for x in v if x is not None]
        return 'n/a' if not v else f'{mean(v):.3f}' + (f' [{min(v):.3f}, {max(v):.3f}]' if len(v) > 1 else '')
    rows = []
    for (fret, strum, song, cycles), runs in sorted(G.items(), key=lambda kv: (SONGS.index(kv[0][2]) if kv[0][2] in SONGS else 9, kv[0])):
        rows.append([song, cycles, fret, strum, len(runs), rng([r['song_f1'] for r in runs]),
                     rng([r['chord_at_stroke'] for r in runs]), rng([r['rhythm_f1'] for r in runs]),
                     rng([r.get('changes_on_cue') for r in runs])])
    md.append(table(rows, ['song', 'bars', 'fretting', 'strumming', 'seeds', 'song F1', 'chord at stroke', 'rhythm F1',
                           'changes on cue']) + '\n')
    md.append('Mean over seeds [lowest, highest seed]. Scripted song player on the same 8 bars: Riptide 1.000, Viva la '
              'Vida 0.983, Fly Me to the Moon 0.948, Stand By Me 0.953 (song F1).\n')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--markdown', type=Path)
    args = a.parse_args()
    F = fretting()
    md = ['# Results by level\n', 'Made by `scripts/rl_morning.py`. Predictions: [experiment-plan-v3.md](experiment-plan-v3.md).\n']
    level1(F, md)
    level2(F, md)
    level3(F, md)
    level4(md)
    level5(md)
    level_shift(F, md)
    text = '\n'.join(md)
    if args.markdown:
        args.markdown.write_text(text, encoding='utf-8')
        print('Saved', args.markdown)
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(text)


if __name__ == '__main__':
    main()
