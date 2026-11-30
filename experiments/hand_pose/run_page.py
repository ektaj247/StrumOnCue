"""One page for a calibration run: per chord, the target diagram next to pictures of what the hand did.

For every chord in the run (passed and failed): the chord-chart diagram (what the
hand is supposed to do), the front and end pictures of the saved pose (the
accepted try, or the best try for a failed chord; drawn by draw_chords.py), and
the result in plain words: which strings sounded and how hard they were pressed
over the 60 s hold, what touched that should not have, and, for barre chords,
the hand placement and pressing segments used (read from the run's log).

    .venv/Scripts/python experiments/hand_pose/run_page.py outputs/holds-human-barre-place-floor \
        --logs outputs/holds-human-barre-place-floor-parts
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chord_chart  # noqa: E402
from chord_chart import CELL_H, CELL_W, diagram  # noqa: E402

FINGER = {'ff': 'index', 'mf': 'middle', 'rf': 'ring', 'lf': 'little', 'th': 'thumb'}
SEGMENT = {'proximal': 'base segment', 'middle': 'middle segment', 'distal': 'fingertip segment',
           'knuckle': 'knuckle', 'metacarpal': 'metacarpal'}
STYLE = ('<style>.title{font-size:18px;font-weight:600;text-anchor:middle;fill:#222}'
         '.frets{font-size:11px;text-anchor:middle;fill:#666}.small{font-size:10px;text-anchor:middle;fill:#777}'
         '.string{stroke:#555;stroke-width:1.2}.fret{stroke:#999;stroke-width:1}.nut{stroke:#222;stroke-width:5}'
         '.open{fill:none;stroke:#555;stroke-width:1.4}.fingertip{fill:#7a1f2b}'
         '.bar{fill:#b8860b;opacity:.9}.dot{font-size:12px;font-weight:700;text-anchor:middle;fill:#fff}'
         '.line{font-size:10.5px;fill:#333}.status{font-size:10.5px;font-weight:600}</style>')


def part(geom):
    """'lh_ffproximal_geom_1' -> 'index base segment'; 'lh_palm_geom_3' -> 'palm'; 'string_G' -> 'G string'."""
    if geom.startswith('string_'):
        return f'{geom[7:]} string'
    m = re.match(r'lh_(ff|mf|rf|lf|th)([a-z]+)_geom', geom)
    if m:
        return f'{FINGER[m.group(1)]} {SEGMENT.get(m.group(2), m.group(2))}'
    m = re.match(r'lh_([a-z]+)_geom', geom)
    return m.group(1) if m else geom


def plain(where):
    """"{'FF:GC2': 'distal'} shift +20 mm, lift -15 mm, slide +6 mm, wrist (0.0, 0.0)" in plain words."""
    import ast
    parts, rest = where.split('} ', 1)
    words = {'distal': 'fingertip segment', 'distal+middle': 'fingertip and middle segments'}
    used = '; '.join(f'{FINGER[k[:2].lower()]} {words.get(v, v)} across {" ".join(k[3:-1])} at fret {k[-1]}'
                     for k, v in ast.literal_eval(parts + '}').items())
    nums = dict(re.findall(r'(shift|lift|slide) ([+-]\d+) mm', rest))
    shift, lift, slide = (int(nums.get(k, 0)) for k in ('shift', 'lift', 'slide'))
    wrist = rest.split('wrist ')[1]
    hand = [f'{abs(shift)} mm toward the {"A" if shift > 0 else "G"} string' if shift else 'not moved across the neck',
            f'{abs(lift)} mm {"further behind the neck" if lift < 0 else "toward the strings"}' if lift else
            'not moved toward or away from the neck',
            f'slid {abs(slide)} mm {"toward the body" if slide > 0 else "toward the nut"}' if slide else 'not slid',
            'wrist straight' if wrist == '(0.0, 0.0)' else f'wrist bend/tilt {wrist} rad']
    return f'pressing with: {used}. Hand: {", ".join(hand)}'


def placements(log):
    """Barre placement lines in trial order, from a per-chord calibration log."""
    out = []
    for line in log.read_text(encoding='utf-8', errors='replace').splitlines():
        m = re.match(r'barre placement( \d+ of \d+)?: (.*)', line)
        if m:
            out.append(m.group(2).split(', score')[0])
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('run', type=Path)
    a.add_argument('--logs', type=Path, help='parallel_calibrate parts folder holding holds-<chord>.log')
    a.add_argument('--title', default=None)
    a = a.parse_args()
    import barre
    barre.install()
    summary = json.loads((a.run / 'summary.json').read_text())
    chords = list(summary['chords'])
    root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, str(HERE / 'draw_chords.py'), str(a.run), *chords], check=True, cwd=root)
    pictures = root / 'outputs/hand-pose/chord-pictures' / a.run.name
    contacts, current = {}, None                  # the "Contacts:" line draw_chords.py writes per chord
    for line in (pictures / 'chords.md').read_text(encoding='utf-8').splitlines():
        if line.startswith('## '):
            current = line[3:].split(':')[0]
        elif line.startswith('Contacts:') and current:
            contacts[current] = line
    diagrams = pictures / 'diagrams'
    diagrams.mkdir(exist_ok=True)
    passed = [c for c in chords if summary['chords'][c]['accepted']]
    page = [f'# {a.title or a.run.name}: {len(passed)} of {len(chords)} passed', '',
            'For each chord, left to right: **target diagram** (what the hand should do: strings G C E A left to '
            'right, nut at the top; dots are fingertips, I index, M middle, R ring, L little; a gold bar is a barre, '
            'with the finger segments that should press), then the **front** picture (looking at the fretboard, '
            'G string on top, nut on the right) and the **end** picture (down the neck from the headstock). Red and '
            'green dots: where each note should be pressed (hidden when a finger covers them). Pictures show the accepted try, or a failed chord\'s best '
            'try, right after the hand landed. Contact markers: blue = a finger pressing its own note with an allowed segment, red = any other place the hand touches a string. Numbers are from the 60 s hold of that pose; a string sounds if '
            'pressed with at least 0.01 N for 95% of the hold.', '']
    for chord in sorted(chords, key=lambda c: (not summary['chords'][c]['accepted'], c)):
        r = summary['chords'][chord]
        ok = r['accepted']
        v = r['verification']
        # The try calibration kept: the accepted one (last), or the lowest loss, its own rule (strum/fretting.py).
        losses = [10 * (1 - t['screen']['hold_fraction']) + t['screen']['unwanted_fraction'] +
                  (0 if t['approach']['pass'] else 1) for t in r['trials']]
        index = len(r['trials']) - 1 if ok else losses.index(min(losses))
        place = placements(a.logs / f'holds-{chord}.log') if a.logs else []
        where = place[index] if index < len(place) else None
        note = 'passes physics' if ok else 'fails physics'
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{CELL_W}" height="{CELL_H}" '
               f'viewBox="0 0 {CELL_W} {CELL_H}" font-family="Segoe UI, Helvetica, Arial, sans-serif">', STYLE,
               f'<rect width="{CELL_W}" height="{CELL_H}" fill="#fff"/>']
        svg += diagram(chord, r['fingering'], 'pass' if ok else 'fail', note) + ['</svg>']
        name = chord.replace('#', 'sharp')
        (diagrams / f'{name}.svg').write_text('\n'.join(svg), encoding='utf-8')
        forces = v.get('mean_target_forces_N', {})
        sounded = [s for s, f in forces.items() if f >= .01]
        silent = [s for s in forces if s not in sounded]
        lines = [f'## {chord}: {"PASSES" if ok else "fails"}', '']
        lines.append(f'- **Strings pressed** (mean force over the hold): '
                     + ', '.join(f'{s} {f:.2f} N' for s, f in forces.items())
                     + (f'. Silent: {", ".join(silent)}.' if silent else '. All sound.'))
        lines.append(f'- **Held** {v["hold_fraction"]:.0%} of the hold; unwanted contact {v["unwanted_fraction"]:.0%} '
                     'of the time' + (': ' + '; '.join(f'{part(x)} on {part(y)}' for x, y in v['unwanted_pairs'])
                                      if v['unwanted_pairs'] else ' (none)') + '.')
        approach = r['trials'][index]['approach']
        if not approach['pass']:
            bad = [f'{ph["phase"]}: ' + '; '.join(f'{part(x)} on {part(y)}' for x, y in ph['unwanted_pairs'])
                   for ph in approach['phases'] if ph['unwanted_pairs']]
            lines.append('- **On the way in:** ' + (' | '.join(bad) if bad else 'the notes did not all sound') + '.')
        lines.append(f'- **Planned reach miss:** ' + ', '.join(f'{FINGER[f.lower()]} {e:.2f} mm'
                                                               for f, e in approach['ik_error_mm'].items()) +
                     f'. Press depth {r["press_depth_m"] * 1000:+.2f} mm (try {index + 1} of {len(r["trials"])}).')
        if where:
            lines.append(f'- **Hand placement:** {plain(where)}.')
        if chord in contacts:
            lines.append(f'- **{contacts[chord].replace("Contacts:", "Contacts (markers in the pictures):")}**')
        lines += ['', f'![{chord} target](diagrams/{name}.svg) ![{chord} front]({name}_front.png) '
                      f'![{chord} end]({name}_end.png)', '']
        page += lines
    (pictures / 'run.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', pictures / 'run.md')


if __name__ == '__main__':
    main()
