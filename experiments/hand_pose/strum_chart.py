"""Strum chart for a song: chord diagrams, then one row per cycle of the strum pattern with the chord over each slot.

A pattern is a string of slots: 'd' downstroke, 'u' upstroke, '.' no strum (the hand stays off the strings).
Each slot is an eighth note. A cycle lists (chord, first slot) pairs: the chord changes at that slot.

    .venv/Scripts/python experiments/hand_pose/strum_chart.py viva-la-vida
writes docs/songs/<song>-strum.svg and docs/songs/<song>-strum.md.
"""
import json
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from chord_chart import diagram, CELL_W  # noqa: E402

SEED = ROOT / 'outputs/hand-pose/seed-variants'   # fingerings as calibrated
SONGS = {
    'viva-la-vida': {
        'title': 'Viva la Vida (Coldplay): strum chart',
        'pattern': 'd.d.d.dd.d.dd.d.',
        'bpm': 138,
        'cycles': [[('C', 1), ('Dsus2', 8)], [('G', 1), ('Em', 8)]],
        'labels': {'Dsus2': 'Dsus2 (D in the original)'},
        'source': 'Pattern and chord timing: our own reading (2026-11-23). Chords: Ultimate Guitar ukulele chart 1383292 '
                  '(capo 1 on the record; no capo modelled, so it sounds a semitone low). Tempo: 138 BPM '
                  '(Ultimate Guitar, Hooktheory).',
        'sections': 'Intro, verses, interludes and outro: the C D G Em loop on repeat. Not in the demo: the '
                    'chorus ending C D Bm Em (Bm fails).',
        'subs': 'D is played as Dsus2 (2 2 0 0): D fails physics on this hand; Dsus2 is a common substitute and passes.',
    },
}

SLOT_W, LEFT, ROW_H = 46, 120, 120


def count(n):
    return ['1', '&', '2', '&', '3', '&', '4', '&'][n % 8]


def arrow(x, y, kind):
    if kind == '.':
        return [f'<circle cx="{x}" cy="{y}" r="3" fill="#bbb"/>']
    down = kind == 'd'
    y1, y2 = (y - 16, y + 16) if down else (y + 16, y - 16)
    tip = y2
    back = -9 if down else 9
    return [f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{tip}" stroke="#222" stroke-width="3"/>',
            f'<path d="M{x - 7},{tip + back} L{x},{tip} L{x + 7},{tip + back}" fill="none" stroke="#222" '
            f'stroke-width="3" stroke-linejoin="round"/>']


def main(name):
    song = SONGS[name]
    seed = json.loads((SEED / 'summary.json').read_text())
    chords = next(c for c in seed['candidates'] if c['mount'] == 'x_30')['chords']
    pattern, n = song['pattern'], len(song['pattern'])
    slot_s = 60 / song['bpm'] / 2
    used = list(dict.fromkeys(c for cycle in song['cycles'] for c, _ in cycle))
    width = max(LEFT + n * SLOT_W + 30, len(used) * CELL_W)
    top = 80 + 270
    height = top + 40 + len(song["cycles"]) * ROW_H + 140
    colours = ['#7a1f2b', '#b8860b', '#2b5d7a', '#4f7a2b', '#6b3f8a']
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
           'font-family="Segoe UI, Helvetica, Arial, sans-serif">',
           '<style>.title{font-size:18px;font-weight:600;text-anchor:middle;fill:#222}'
           '.frets{font-size:11px;text-anchor:middle;fill:#666}.small{font-size:10px;text-anchor:middle;fill:#777}'
           '.string{stroke:#555;stroke-width:1.2}.fret{stroke:#999;stroke-width:1}.nut{stroke:#222;stroke-width:5}'
           '.open{fill:none;stroke:#555;stroke-width:1.4}.fingertip{fill:#7a1f2b}'
           '.bar{fill:#b8860b;opacity:.9}.dot{font-size:12px;font-weight:700;text-anchor:middle;fill:#fff}'
           '.line{font-size:10.5px;fill:#333}.status{font-size:10.5px;font-weight:600}</style>',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="12" y="28" font-size="18" font-weight="600" fill="#222">{escape(song["title"])}</text>',
           f'<text x="12" y="50" font-size="12" fill="#444">Pattern {escape(pattern)} on repeat, {song["bpm"]} BPM: '
           f'each slot is an eighth note ({slot_s:.3f} s), one cycle is {n} slots (two bars, {n * slot_s:.2f} s).</text>',
           f'<text x="12" y="68" font-size="12" fill="#444">{escape(song["subs"])}</text>']
    for i, chord in enumerate(used):                     # diagrams
        label = 'G3' if chord == 'G' else chord
        svg.append(f'<g transform="translate({i * CELL_W},{80})">')
        svg += diagram(song['labels'].get(chord, chord), chords[label]['fingering'], 'none', '')
        svg.append('</g>')
    colour = {c: colours[i % len(colours)] for i, c in enumerate(used)}
    y0 = top + 20
    svg.append(f'<text x="12" y="{y0}" font-size="11" fill="#555">slot</text>')
    svg.append(f'<text x="12" y="{y0 + 16}" font-size="11" fill="#555">count</text>')
    for k in range(n):
        x = LEFT + k * SLOT_W + SLOT_W / 2
        svg.append(f'<text x="{x}" y="{y0}" font-size="11" text-anchor="middle" fill="#555">{k + 1}</text>')
        svg.append(f'<text x="{x}" y="{y0 + 16}" font-size="12" text-anchor="middle" fill="#222" '
                   f'font-weight="{700 if k % 2 == 0 else 400}">{escape(count(k))}</text>')
    for k in range(0, n + 1, 8):                         # bar lines, under the chord bands
        x = LEFT + k * SLOT_W
        svg.append(f'<line x1="{x}" y1="{y0 + 24}" x2="{x}" y2="{y0 + 34 + len(song["cycles"]) * ROW_H - 20}" '
                   'stroke="#999" stroke-width="1.5"/>')
    for r, cycle in enumerate(song['cycles']):
        y = y0 + 34 + r * ROW_H
        svg.append(f'<text x="12" y="{y + 22}" font-size="12" font-weight="600" fill="#222">cycle {r + 1}</text>')
        starts = [s for _, s in cycle] + [n + 1]
        for (chord, start), end in zip(cycle, starts[1:]):
            x1, x2 = LEFT + (start - 1) * SLOT_W, LEFT + (end - 1) * SLOT_W
            svg.append(f'<rect x="{x1 + 2}" y="{y}" width="{x2 - x1 - 4}" height="30" rx="6" fill="{colour[chord]}"/>')
            svg.append(f'<text x="{x1 + 10}" y="{y + 20}" font-size="14" font-weight="700" fill="#fff">'
                       f'{escape(chord)}  ({end - start} slots)</text>')
        for k, kind in enumerate(pattern):
            svg += arrow(LEFT + k * SLOT_W + SLOT_W / 2, y + 66, kind)
        for _, start in cycle[1:]:
            x = LEFT + (start - 1) * SLOT_W
            svg.append(f'<line x1="{x}" y1="{y - 6}" x2="{x}" y2="{y + 90}" stroke="#c62828" stroke-width="2" '
                       'stroke-dasharray="4 3"/>')
    y = y0 + 34 + len(song['cycles']) * ROW_H + 4
    hits = [k for k, c in enumerate(pattern) if c != '.']
    notes = ['Arrow down: downstroke (G to A). Grey dot: no strum, the hand stays off the strings. Bold count: on the '
             'beat. Grey lines: bar lines.',
             'Red dashed line: chord change inside the cycle. The other change is at slot 1 of the next cycle.',
             escape(song['sections'])] + [escape(s.strip() + '.') for s in song['source'].rstrip('.').split('. ')]
    for line in notes:
        svg.append(f'<text x="12" y="{y}" font-size="11" fill="#444">{line}</text>')
        y += 17
    svg.append('</svg>')
    out = ROOT / 'docs/songs'
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{name}-strum.svg').write_text('\n'.join(svg), encoding='utf-8')

    # text page: grid, timing, and how long each chord change has
    rows = ['| Slot | ' + ' | '.join(str(k + 1) for k in range(n)) + ' |', '|---' * (n + 1) + '|',
            '| Count | ' + ' | '.join(count(k) for k in range(n)) + ' |',
            '| Strum | ' + ' | '.join(c if c != '.' else '·' for c in pattern) + ' |']
    for r, cycle in enumerate(song['cycles']):
        cells, starts = [], dict((s, c) for c, s in cycle)
        current = None
        for k in range(n):
            current = starts.get(k + 1, current)
            cells.append(f'**{current}**' if k + 1 in starts else '–')
        rows.append(f'| Cycle {r + 1} | ' + ' | '.join(cells) + ' |')
    changes = []
    flat = [(c, (r * n) + s) for r, cycle in enumerate(song['cycles']) for c, s in cycle]
    total = len(song['cycles']) * n
    for i, (chord, at) in enumerate(flat):
        nxt, nat = flat[(i + 1) % len(flat)]
        nat = nat if nat > at else nat + total
        last = max(k for k in range(at, nat) if pattern[(k - 1) % n] != '.')
        gap = (nat - last) * slot_s
        changes.append(f'| {chord} → {nxt} | slot {(last - 1) % n + 1} | slot {(nat - 1) % n + 1} | '
                       f'{nat - last} slot{"s" if nat - last > 1 else ""} = {gap:.2f} s |')
    page = [f'# {song["title"]}', '', f'![strum chart]({name}-strum.svg)', '',
            f'Pattern `{pattern}` on repeat at {song["bpm"]} BPM. Each slot is an eighth note ({slot_s:.3f} s); '
            f'one cycle is {n} slots (two bars of 4/4, {n * slot_s:.2f} s) and holds two chords. '
            f'{len(hits)} downstrokes per cycle, no upstrokes.', '',
            *rows, '', song['sections'], '', song['subs'], '',
            '**Time for each chord change** (from the last strum of one chord to the first strum of the next):', '',
            '| Change | Last strum | Next strum | Time to change |', '|---|---|---|---|', *changes, '',
            f'**What this asks of the hands.** The change in the middle of each cycle gets one slot '
            f'({slot_s:.2f} s): the next chord must be pressed {slot_s * 1000:.0f} ms after the previous strum, the '
            'tightest deadline in our songs (the robot\'s "on cue" test). Every downstroke is followed by a silent '
            'return to the top of the strings (the hand passes above them, as a player\'s missed upstroke); after '
            f'slots 7 and 12 the next downstroke comes one slot later, so that return takes {slot_s * 1000:.0f} ms. '
            'Neither has been tested yet: the strummer plays three strokes per chord at 70 BPM today.', '',
            song['source'], '']
    (out / f'{name}-strum.md').write_text('\n'.join(page), encoding='utf-8')
    print('Saved', out / f'{name}-strum.svg', 'and', out / f'{name}-strum.md')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'viva-la-vida')
