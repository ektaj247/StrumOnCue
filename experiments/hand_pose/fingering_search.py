"""Try every fingering of a chord in a fixed forearm pose, with the strict static check.

For each chord, every way of giving its pressed notes to distinct fingers
(index FF, middle MF, ring RF, little LF) is scored with check_hand_pose's
rules and idle fingers making room (idle_space.py): right string and fret by
real contact, no clashes or wrong touches on the way in, no penetration.
Passing fingerings are listed most natural first: fewer places where a
higher-numbered finger sits on a lower fret than a lower-numbered one, then
without the little finger.

    .venv/Scripts/python experiments/hand_pose/fingering_search.py Dm G7 E7
"""
import itertools
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_hand_pose as chp  # noqa: E402
import chords10  # noqa: E402

ROOT = HERE.parents[1]
POSE = ROOT / 'outputs/hand-pose/20261121-021900/best.json'
SEED = ROOT / 'outputs/hand-pose/seed-10-chords'
ORDER = ('FF', 'MF', 'RF', 'LF')


def natural(fingering):
    """(order breaks, uses little finger): lower is more natural."""
    breaks = sum(1 for (f1, _, n1), (f2, _, n2) in itertools.combinations(fingering, 2)
                 if (ORDER.index(f1) - ORDER.index(f2)) * (n1 - n2) < 0)
    return breaks, any(f == 'LF' for f, _, _ in fingering)


def main():
    chords = sys.argv[1:] or ['Dm', 'G7', 'E7']
    chords10.install()
    chp.SEEDS = SEED
    run = ROOT / 'outputs/hand-pose' / ('fingerings-' + time.strftime('%Y%m%d-%H%M%S'))
    run.mkdir(parents=True)
    checker = chp.Checker(chp.make_base_scene(run))
    best = json.loads(POSE.read_text())
    pose = checker.pose([best[n] for n in chp.NAMES])
    report = {}
    for chord in chords:
        frets = chords10.NEW[chord][0] if chord in chords10.NEW else None
        notes = [(s, n) for s, n in zip(('G', 'C', 'E', 'A'), frets) if n > 0]
        rows = []
        for fingers in itertools.permutations(ORDER, len(notes)):
            fingering = [[f, s, n] for f, (s, n) in zip(fingers, notes)]
            checker.chords = {chord: {'label': chord, 'fingering': fingering}}
            r = checker.evaluate(*pose, ik='space')[chord]
            ok = r['miss_mm'] < chp.MISS_OK_MM and r['pen_mm'] < chp.PEN_OK_MM and not r['wrong'] and not r['path']
            rows.append((ok, natural(fingering), fingering, r))
        passing = sorted([x for x in rows if x[0]], key=lambda x: x[1])
        print(f'\n{chord}: frets {frets}, {len(rows)} fingerings tried, {len(passing)} pass')
        for _, (breaks, little), fingering, _ in passing:
            text = ', '.join(f'{f} {s}{n}' for f, s, n in fingering)
            print(f'   pass  {text:32s} order breaks {breaks}{"  (uses little finger)" if little else ""}')
        if not passing:
            closest = sorted(rows, key=lambda x: x[3]['miss_mm'] + 5 * (len(x[3]['wrong']) + len(x[3]['path'])))[:3]
            for _, _, fingering, r in closest:
                text = ', '.join(f'{f} {s}{n}' for f, s, n in fingering)
                print(f'   close {text:32s} miss {r["miss_mm"]:.1f} mm, {", ".join(r["wrong"] + r["path"]) or "-"}')
        report[chord] = [{'fingering': f, 'order_breaks': b, 'little_finger': l} for _, (b, l), f, _ in passing]
    (run / 'fingerings.json').write_text(json.dumps(report, indent=2) + '\n')
    print('\nSaved', run / 'fingerings.json')


if __name__ == '__main__':
    main()
