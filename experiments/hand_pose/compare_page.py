"""Side-by-side page of static-check runs: per chord, the target diagram, then each run's pictures and verdict.

    .venv/Scripts/python experiments/hand_pose/compare_page.py --out outputs/hand-pose/chord-pictures/barre-compare \
        "real hand=outputs/hand-pose/chord-pictures/trueshape-barre-static" \
        "fingertip free to bend back=outputs/hand-pose/chord-pictures/freetip-static"

Each run folder holds a chords.md page and pictures from draw_static.py / parallel_static.py.
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from chord_chart import CELL_H, CELL_W, diagram  # noqa: E402
from run_page import STYLE  # noqa: E402


def verdicts(page):
    """chord -> (passes?, rest of the verdict text) from a draw_static chords.md page."""
    out, chord = {}, None
    for line in page.read_text(encoding='utf-8').splitlines():
        m = re.match(r'## (.+?): (passes|fails|no result)', line)
        if m:
            chord = m.group(1)
            out[chord] = [m.group(2) == 'passes', '']
        elif chord and line.startswith('Fingering:'):
            out[chord][1] = line.split('. ', 1)[1] if '. ' in line else line
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--seed', type=Path, default=Path('outputs/hand-pose/seed-place-barre-nofloor'))
    a.add_argument('--intro', default='')
    a.add_argument('runs', nargs='+', help='"label=folder"')
    a = a.parse_args()
    import barre
    barre.install()
    runs = [(r.split('=', 1)[0], Path(r.split('=', 1)[1])) for r in a.runs]
    seen = {label: verdicts(folder / 'chords.md') for label, folder in runs}
    seed = json.loads((a.seed / 'summary.json').read_text())
    entry = next(c for c in seed['candidates'] if c['mount'] == 'x_30')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'diagrams').mkdir(exist_ok=True)
    counts = ', '.join(f'{label}: {sum(v[0] for v in seen[label].values())} of {len(seen[label])} pass'
                       for label, _ in runs)
    page = ['# Barre chords, static check side by side', '', counts + '.', '', a.intro, '',
            'Per chord: the **target diagram** (strings G C E A left to right, nut at the top; gold bar: the barre, '
            'with the finger segments that should press), then each run\'s **front** picture (looking at the '
            'fretboard, G string on top, nut on the right) and **end** picture (down the neck from the headstock). '
            'Green dots: where each note should be pressed.', '']
    for label in entry['selected_chords']:
        fingering = entry['chords'][label]['fingering']
        name = label.replace('#', 'sharp')
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{CELL_W}" height="{CELL_H}" '
               f'viewBox="0 0 {CELL_W} {CELL_H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">', STYLE,
               f'<rect width="{CELL_W}" height="{CELL_H}" fill="#fff"/>']
        svg += diagram(label, fingering, 'none', 'target') + ['</svg>']
        (a.out / 'diagrams' / f'{name}.svg').write_text('\n'.join(svg), encoding='utf-8')
        page += [f'## {label}', '', f'![{label} target](diagrams/{name}.svg)', '']
        for run_label, folder in runs:
            ok, text = seen[run_label].get(label, [False, 'not run'])
            rel = Path(os.path.relpath(folder, a.out)).as_posix()
            page += [f'**{run_label}: {"passes" if ok else "fails"}.** {text}', '',
                     f'![front]({rel}/{name}_front.png) ![end]({rel}/{name}_end.png)', '']
    (a.out / 'compare.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', a.out / 'compare.md')


if __name__ == '__main__':
    main()
