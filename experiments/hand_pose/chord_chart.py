"""Chord chart: one diagram per chord showing which finger presses where, as an SVG page.

Standard ukulele diagrams: strings G C E A from left to right, the nut at the top,
frets 1-4 downward. A dot is a fingertip press, marked with the finger:
I index, M middle, R ring, L little. A bar is a barre: one finger lying across
several strings, labelled with the segments that press (the fingertip segment
alone, or the fingertip and middle segments); the rest of that finger stays off
the strings. "o" above a string: played open. A status line under each diagram
comes from a calibration summary (physics) when one is given.

    .venv/Scripts/python experiments/hand_pose/chord_chart.py \
        --seed outputs/hand-pose/seed-all-slide-gravity --physics outputs/holds-human-all \
        --out outputs/hand-pose/chord-chart
"""
import argparse
import json
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import barre  # noqa: E402

STRINGS = ('G', 'C', 'E', 'A')
LETTER = {'FF': 'I', 'MF': 'M', 'RF': 'R', 'LF': 'L'}
NAME = {'FF': 'index', 'MF': 'middle', 'RF': 'ring', 'LF': 'little'}
SEGMENT_WORDS = {('distal',): 'fingertip segment', ('distal', 'middle'): 'fingertip + middle segments'}
COLOURS = {'pass': '#2e7d32', 'pass*': '#9a6b00', 'fail': '#c62828', 'none': '#666666'}
CELL_W, CELL_H, PER_ROW = 190, 300, 6
SHORT = {('distal',): 'tip', ('distal', 'middle'): 'tip + middle', ('distal', 'middle', 'proximal'): 'whole finger'}
X0, Y0, DX, DY = 45, 70, 30, 32          # first string x, nut y, string spacing, fret spacing


def diagram(name, fingering, status, note):
    """SVG group for one chord, drawn at the origin."""
    out = [f'<text x="{X0 + 1.5 * DX}" y="28" class="title">{escape(name)}</text>']
    frets = {s: 0 for s in STRINGS}
    for _, s, n in fingering:
        frets[s] = max(frets[s], n)
    out.append(f'<text x="{X0 + 1.5 * DX}" y="46" class="frets">{" ".join(str(frets[s]) for s in STRINGS)}</text>')
    for i in range(4):                                     # strings
        x = X0 + i * DX
        out.append(f'<line x1="{x}" y1="{Y0}" x2="{x}" y2="{Y0 + 4 * DY}" class="string"/>')
        out.append(f'<text x="{x}" y="{Y0 + 4 * DY + 16}" class="small">{STRINGS[i]}</text>')
        if frets[STRINGS[i]] == 0:
            out.append(f'<circle cx="{x}" cy="{Y0 - 9}" r="5" class="open"/>')
    out.append(f'<line x1="{X0 - 2}" y1="{Y0}" x2="{X0 + 3 * DX + 2}" y2="{Y0}" class="nut"/>')
    for n in range(1, 5):                                  # frets
        y = Y0 + n * DY
        out.append(f'<line x1="{X0}" y1="{y}" x2="{X0 + 3 * DX}" y2="{y}" class="fret"/>')
        out.append(f'<text x="{X0 - 16}" y="{y - DY / 2 + 4}" class="small">{n}</text>')
    assign = barre.group(fingering)
    lines = []
    for finger, value in assign.items():
        strings, fret = barre.strings_of(value[0]), value[1]
        y = Y0 + (fret - .5) * DY
        if barre.is_barre(value):
            xs = [X0 + STRINGS.index(s) * DX for s in strings]
            out.append(f'<rect x="{min(xs) - 11}" y="{y - 11}" width="{max(xs) - min(xs) + 22}" height="22" rx="11" '
                       f'class="bar"/>')
            for x in xs:
                out.append(f'<text x="{x}" y="{y + 5}" class="dot">{LETTER[finger]}</text>')
            parts = barre.pressing_parts(finger, value)
            lines.append(f'{NAME[finger]} barre {"".join(strings)}{fret} ({SHORT.get(tuple(parts), "+".join(parts))})')
        else:
            x = X0 + STRINGS.index(strings[0]) * DX
            out.append(f'<circle cx="{x}" cy="{y}" r="11" class="fingertip"/>')
            out.append(f'<text x="{x}" y="{y + 5}" class="dot">{LETTER[finger]}</text>')
            lines.append(f'{NAME[finger]} fingertip: {strings[0]}{fret}')
    if not fingering:
        lines.append('no finger presses; all strings open')
    y = Y0 + 4 * DY + 36
    for line in lines:
        out.append(f'<text x="8" y="{y}" class="line">{escape(line)}</text>')
        y += 14
    out.append(f'<text x="8" y="{y + 4}" class="status" fill="{COLOURS[status]}">{escape(note)}</text>')
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--seed', type=Path, required=True, help='seed folder whose summary lists the chords and fingerings')
    a.add_argument('--physics', type=Path, nargs='*', default=[],
                   help='calibration folders; later ones override earlier ones for the same chord')
    a.add_argument('--exception', type=Path, nargs='*', default=[],
                   help='calibration folders run with the palm exception (accepted there = passes only with it)')
    a.add_argument('--static', type=Path, nargs='*', default=[],
                   help='chords.md pages from draw_static.py / parallel_static.py, for chords with no physics result')
    a.add_argument('--sound', action='store_true',
                   help='judge by the sound rule (sound.json in the --physics folders, sound_rule.py), '
                        'with the strict rule as the second score')
    a.add_argument('--chords', nargs='*', help='seed labels to draw, in order (default: the seed selected chords)')
    a.add_argument('--title', default='Chord chart: which finger presses where')
    a.add_argument('--out', type=Path, required=True)
    a = a.parse_args()
    seed = json.loads((a.seed / 'summary.json').read_text())
    entry = next(c for c in seed['candidates'] if c['mount'] == 'x_30')
    status = {}
    for page in a.static:
        for line in page.read_text(encoding='utf-8').splitlines():
            if line.startswith('## ') and '(static)' in line:
                chord, verdict = line[3:].split(':', 1)
                status[chord.strip()] = (('none', 'passes static check; no physics yet') if 'passes' in verdict
                                         else ('fail', 'fails static check'))
    for folder in a.physics:
        sound = {}
        if a.sound and (folder / 'sound.json').exists():
            sound = json.loads((folder / 'sound.json').read_text())['chords']
        for chord, record in json.loads((folder / 'summary.json').read_text())['chords'].items():
            if chord in sound:
                r = sound[chord]
                heard = r['pass']
                clean = not r.get('hold_unwanted_fraction') and not r.get('approach_unwanted_fraction')
                status[chord] = (('pass', 'sounds right, clean contact') if heard and clean else
                                 ('pass*', 'sounds right, unwanted contact') if heard else
                                 ('fail', 'wrong or missing note'))
            else:
                status[chord] = ('pass', 'passes physics') if record['accepted'] else ('fail', 'fails physics')
    for folder in a.exception:
        for chord, record in json.loads((folder / 'summary.json').read_text())['chords'].items():
            if record['accepted'] and status.get(chord, ('',))[0] != 'pass':
                status[chord] = ('pass*', 'passes only with palm exception')
    chords = [('G' if label == 'G3' else label, entry['chords'][label]['fingering']) for label in (a.chords or entry['selected_chords'])]
    rows = (len(chords) + PER_ROW - 1) // PER_ROW
    width, height = PER_ROW * CELL_W, rows * CELL_H + 70
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="Segoe UI, Helvetica, Arial, sans-serif">',
           '<style>.title{font-size:18px;font-weight:600;text-anchor:middle;fill:#222}'
           '.frets{font-size:11px;text-anchor:middle;fill:#666}.small{font-size:10px;text-anchor:middle;fill:#777}'
           '.string{stroke:#555;stroke-width:1.2}.fret{stroke:#999;stroke-width:1}.nut{stroke:#222;stroke-width:5}'
           '.open{fill:none;stroke:#555;stroke-width:1.4}.fingertip{fill:#7a1f2b}'
           '.bar{fill:#b8860b;opacity:.9}.dot{font-size:12px;font-weight:700;text-anchor:middle;fill:#fff}'
           '.line{font-size:10.5px;fill:#333}.status{font-size:10.5px;font-weight:600}</style>',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="12" y="26" font-size="16" font-weight="600" fill="#222">{escape(a.title)}</text>',
           '<text x="12" y="46" font-size="11" fill="#555">Strings G C E A left to right, nut at the top. Dots: fingertip '
           'press (I index, M middle, R ring, L little). Gold bar: barre, with the segments that press. o: open string.</text>',
           '<text x="12" y="62" font-size="11" fill="#555">Status colour: green sounds right with clean contact, amber sounds right with unwanted contact, red fails.</text>']
    for i, (name, fingering) in enumerate(chords):
        col, row = i % PER_ROW, i // PER_ROW
        kind, note = status.get(name, ('none', 'not run with physics yet'))
        svg.append(f'<g transform="translate({col * CELL_W},{70 + row * CELL_H})">')
        svg += diagram(name, fingering, kind, note)
        svg.append('</g>')
    svg.append('</svg>')
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'chord-chart.svg').write_text('\n'.join(svg), encoding='utf-8')
    page = [f'# {a.title}', '', '![chord chart](chord-chart.svg)', '', '| Chord | Frets (G C E A) | Who presses where | Status |',
            '|---|---|---|---|']
    for name, fingering in chords:
        frets = {s: 0 for s in STRINGS}
        for _, s, n in fingering:
            frets[s] = max(frets[s], n)
        words = []
        for finger, value in barre.group(fingering).items():
            strings, fret = barre.strings_of(value[0]), value[1]
            if barre.is_barre(value):
                parts = barre.pressing_parts(finger, value)
                words.append(f'{NAME[finger]} barre ({SEGMENT_WORDS.get(tuple(parts))}) across {" ".join(strings)} at {fret}')
            else:
                words.append(f'{NAME[finger]} fingertip {strings[0]}{fret}')
        words = '; '.join(words) or 'none (all open)'
        page.append(f'| {name} | {" ".join(str(frets[s]) for s in STRINGS)} | {words} | '
                    f'{status.get(name, ("none", "not run with physics yet"))[1]} |')
    (a.out / 'chord-chart.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('wrote', a.out / 'chord-chart.svg', 'and chord-chart.md')


if __name__ == '__main__':
    main()
