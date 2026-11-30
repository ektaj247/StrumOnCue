"""Check our fingerings against the finger-order rules of Synchronize Dual Hands for Physics-Based Dexterous Guitar
Playing (arXiv 2409.16629, 2024, section 5.1 and Fig. 4): fingers do not cross (index, middle, ring and little press
frets in non-decreasing order), and each finger presses on one fret only. Adopted 2026-11-23 as a sanity check on
our hand-picked fingerings: a violation means an unusual, likely awkward shape.

    .venv/Scripts/python experiments/hand_pose/fingering_rules.py outputs/hand-pose/seed-place-nofloor
"""
import json
import sys
from pathlib import Path

ORDER = ['FF', 'MF', 'RF', 'LF']


def check(fingering):
    frets = {}
    for finger, _, fret in fingering:
        frets.setdefault(finger, set()).add(fret)
    problems = [f'{f} on frets {sorted(v)}' for f, v in frets.items() if len(v) > 1]
    used = [(ORDER.index(f), min(v), f) for f, v in frets.items()]
    used.sort()
    for (_, a, fa), (_, b, fb) in zip(used, used[1:]):
        if b < a:
            problems.append(f'{fb} (fret {b}) crosses {fa} (fret {a})')
    return problems


if __name__ == '__main__':
    seed = json.loads((Path(sys.argv[1]) / 'summary.json').read_text())
    entry = next(c for c in seed['candidates'] if c['mount'] == 'x_30')
    bad = {c: check(entry['chords'][c]['fingering']) for c in entry['selected_chords']}
    bad = {c: p for c, p in bad.items() if p}
    print(f'{len(entry["selected_chords"]) - len(bad)} of {len(entry["selected_chords"])} fingerings follow the rules')
    for c, p in bad.items():
        print(f'  {c}: {"; ".join(p)}   fingering {entry["chords"][c]["fingering"]}')
