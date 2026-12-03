"""Strumming results after the CARC runs: the tables for the slides and the report, from the trained models.

Expects the final models copied from CARC as <models>/<run name>/model_<N>.pt, run names as in the jobs
(strum-s42, strum-residual-s1, strum-residual-shift-s2, ...), and the fretting checkpoints in
outputs/rl-checkpoints/v2-s<seed>/.

    python scripts/rl_strum_report.py --models outputs/rl-checkpoints/strum train     # every run, training pairs
    python scripts/rl_strum_report.py --models ... shift                             # residual vs residual-shift, moved ukulele
    python scripts/rl_strum_report.py --models ... songs                             # both learned hands, song excerpts
    python scripts/rl_strum_report.py --models ... heldout --variant strum-residual  # once, after choosing on dev

Every evaluation lands in outputs/rl-strum-report/<step>/<run>[...]/ (summary.json); each step prints its table.
Song excerpts stay under about 8 s, before the strumming hand's finger drift matters (docs/rl-strumming.md).
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/rl-strum-report'
SHIFTS = {'none': (0, 0, 0), '1 mm toward the hand': (0, 0, 1), '1 mm away from the hand': (0, 0, -1),
          '2 mm across': (0, 2, 0), '2 mm across, other way': (0, -2, 0)}
# Bars per song excerpt, each about 6.5-7.5 s including the 0.5 s lead-in.
EXCERPTS = {'riptide': 4, 'viva-la-vida': 2, 'fly-me-to-the-moon': 3, 'stand-by-me': 3}


def runs(models):
    """{run name: (variant, seed, model path)} for every run folder with a model in it."""
    out = {}
    for d in sorted(Path(models).iterdir()):
        m = re.fullmatch(r'(strum(?:-[a-z-]+?)?)-s(\d+)', d.name)
        ckpts = sorted(d.glob('model_*.pt'), key=lambda p: int(p.stem.split('_')[1]))
        if m and ckpts:
            out[d.name] = (m.group(1), int(m.group(2)), ckpts[-1])
    if not out:
        sys.exit(f'No <variant>-s<seed>/model_*.pt folders under {models}')
    return out


def call(script, folder, *args):
    """Run one evaluation unless its summary exists; return the summary."""
    summary = folder / 'summary.json'
    if not summary.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / 'scripts' / script), *map(str, args), '--output', str(folder)]
        print('$', ' '.join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return json.loads(summary.read_text())


def spread(values):
    v = np.asarray(values, dtype=float)
    return f'{v.mean():.3f} [{v.min():.3f}, {v.max():.3f}]' if len(v) > 1 else f'{v[0]:.3f}'


def by_variant(rows):
    groups = {}
    for variant, value in rows:
        groups.setdefault(variant, []).append(value)
    return groups


def step_split(rs, split, rollouts, variants=None):
    rows = []
    for name, (variant, seed, ckpt) in rs.items():
        if variants and variant not in variants:
            continue
        s = call('rl_strum_eval.py', OUT / split / name, '--checkpoint', ckpt, '--split', split,
                 '--variant', variant, '--rollouts', rollouts)
        rows.append((variant, s))
    print(f'\n{split}: note F1, mean over seeds [range]')
    print('| Variant | Note F1 | Hit rate | Extra rate | Mutes | Onset error (ms) |')
    print('|---|---|---|---|---|---|')
    for variant, ss in by_variant(rows).items():
        mute = [s['mute_success'] for s in ss if s['mute_success'] is not None]
        print(f"| {variant} | {spread([s['note_f1'] for s in ss])} | {spread([s['hit_rate'] for s in ss])} | "
              f"{spread([s['extra_rate'] for s in ss])} | {spread(mute) if mute else 'n/a'} | "
              f"{np.mean([s['onset_error_ms'] for s in ss]):.1f} |")


def step_shift(rs, rollouts):
    table = {}
    for name, (variant, seed, ckpt) in rs.items():
        if variant not in ('strum-residual', 'strum-residual-shift'):
            continue
        for label, mm in SHIFTS.items():
            tag = '_'.join(f'{v:g}' for v in mm)
            s = call('rl_strum_eval.py', OUT / 'shift' / f'{name}-shift{tag}', '--checkpoint', ckpt, '--split', 'train',
                     '--variant', variant, '--rollouts', rollouts, '--shift-mm', *mm)
            table.setdefault((label, variant), []).append((s['note_f1'], s['mute_success']))
    print('\nHidden shift, training pairs: note F1 and mutes, mean over seeds [range]')
    print('| Shift | strum-residual F1 | mutes | strum-residual-shift F1 | mutes |')
    print('|---|---|---|---|---|')
    for label in SHIFTS:
        cells = []
        for variant in ('strum-residual', 'strum-residual-shift'):
            v = table.get((label, variant), [])
            cells += [spread([f for f, _ in v]) if v else 'n/a',
                      spread([m for _, m in v if m is not None]) if v else 'n/a']
        print(f'| {label} | ' + ' | '.join(cells) + ' |')
    print('Scripted strummer for comparison: none 1.000 (12/12 mutes), 1 mm away 0.791 (0/12), 1 mm toward 0.947, '
          '2 mm across 0.998 (0/12).')


def step_songs(rs, fret_seeds, rollouts, variants):
    rows = []
    for name, (variant, seed, ckpt) in rs.items():
        if variant not in variants:
            continue
        for song, bars in EXCERPTS.items():
            for fret_seed in fret_seeds:
                fret = ROOT / f'outputs/rl-checkpoints/v2-s{fret_seed}/model_2999.pt'
                s = call('rl_song.py', OUT / 'songs' / f'{song}-{name}-fret{fret_seed}', song, '--cycles', bars,
                         '--rollouts', rollouts, '--fret', fret, '--strum', ckpt, '--strum-variant', variant)
                rows.append((variant, song, s))
        for song, bars in EXCERPTS.items():          # the learned strumming hand with the scripted fretting stand-in
            s = call('rl_song.py', OUT / 'songs' / f'{song}-{name}-fretscripted', song, '--cycles', bars,
                     '--rollouts', rollouts, '--strum', ckpt, '--strum-variant', variant)
            rows.append((variant + ' + scripted fretting', song, s))
    print('\nSongs, both learned hands (fretting v2), excerpts: mean over seeds [range]')
    print('| Strumming | Song | Song F1 | Rhythm F1 | Chord at stroke |')
    print('|---|---|---|---|---|')
    groups = {}
    for variant, song, s in rows:
        groups.setdefault((variant, song), []).append(s)
    for (variant, song), ss in groups.items():
        print(f"| {variant} | {song} | {spread([s['song_f1'] for s in ss])} | {spread([s['rhythm_f1'] for s in ss])} | "
              f"{spread([s['chord_at_stroke'] for s in ss])} |")


def main():
    global OUT
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('step', choices=['train', 'dev', 'shift', 'songs', 'heldout'])
    a.add_argument('--models', type=Path, required=True, help='folder of <variant>-s<seed>/model_*.pt')
    a.add_argument('--variant', help='heldout: the condition chosen on dev (run once)')
    a.add_argument('--song-variants', nargs='+', default=['strum-residual', 'strum'])
    a.add_argument('--fret-seeds', nargs='+', type=int, default=[42, 1, 2])
    a.add_argument('--rollouts', type=int, default=32)
    a.add_argument('--out', type=Path, default=ROOT / 'outputs/rl-strum-report', help='where the evaluations go')
    args = a.parse_args()
    OUT = args.out
    rs = runs(args.models)
    print('Runs:', ', '.join(f'{n} ({p.name})' for n, (_, _, p) in rs.items()))
    if args.step in ('train', 'dev'):
        step_split(rs, args.step, args.rollouts)
    elif args.step == 'shift':
        step_shift(rs, args.rollouts)
    elif args.step == 'songs':
        step_songs(rs, args.fret_seeds, max(4, args.rollouts // 4), args.song_variants)
    else:
        if not args.variant:
            sys.exit('heldout needs --variant: the condition chosen on dev')
        for split in ('heldout-pair', 'heldout-tempo'):
            step_split(rs, split, args.rollouts, variants={args.variant})


if __name__ == '__main__':
    main()
