"""Charts for the report, written as SVG (render to PNG with any browser).

    python scripts/report_figures.py [--rl outputs/rl-results.json] [--out docs/report/figures]

fig_arm_move.svg   chord changes that succeed, without and with an arm move: scripted player (songs, on cue)
                   and the learned policy (development changes, held), with 95% intervals for the policy
fig_chords.svg     share of chords the hand can hold: open chords, barre chords as built, barre chords with a
                   fingertip joint that can bend backward

Numbers and where they come from:
  scripted player: experiments/hand_pose/README.md, step 69 (75 of 75 changes without an arm move on cue,
                   23 of 112 with one, default settings, five demo songs)
  learned policy:  rl_results.py output (--rl), development split, strict rule; falls back to the values of
                   2026-11-30 (three seeds, jobs 15143800-02) if no file is given
  chords:          docs/chords/chord-table.md (27 of 29 open chords) and hand-pose log step 55 (barre 1 and 6 of 14)

Colours: the reference categorical palette's first two slots (blue, orange), checked with the dataviz validator
(lightness band, chroma, colour-blind separation and contrast all pass on a light surface).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = '#2a78d6', '#eb6834'
INK, SOFT, GRID, SURFACE = '#0b0b0b', '#52514e', '#d9d7d2', '#fcfcfb'
FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"

RL_FALLBACK = {'no arm move': (0.684, (0.524, 0.838)), 'arm moves': (0.269, (0.168, 0.384))}


def text(x, y, s, size=15, fill=INK, anchor='middle', weight=400):
    return f"<text x='{x:.1f}' y='{y:.1f}' {FONT} font-size='{size}' fill='{fill}' text-anchor='{anchor}' font-weight='{weight}'>{s}</text>"


def bar(x, y0, w, h, colour):
    """A bar standing on the baseline y0, 4 px rounded at the top only."""
    if h <= 0:
        return ''
    r = min(4, h)
    return (f"<path d='M{x:.1f},{y0:.1f} V{y0 - h + r:.1f} Q{x:.1f},{y0 - h:.1f} {x + r:.1f},{y0 - h:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y0 - h:.1f} {x + w:.1f},{y0 - h + r:.1f} V{y0:.1f} Z' fill='{colour}'/>")


def axis(left, right, top, base, ticks=(0, .25, .5, .75, 1.)):
    out = []
    for t in ticks:
        y = base - t * (base - top)
        out.append(f"<line x1='{left}' x2='{right}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}' stroke-width='1'/>")
        out.append(text(left - 8, y + 5, f'{int(t * 100)}%', 13, SOFT, 'end'))
    out.append(f"<line x1='{left}' x2='{right}' y1='{base}' y2='{base}' stroke='{SOFT}' stroke-width='1.5'/>")
    return out


def arm_move_figure(rl):
    w, h, left, right, top, base = 760, 480, 70, 740, 110, 400
    groups = [('no arm move', 1.0, '75 of 75'), ('arm moves', 23 / 112, '23 of 112')]
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
             f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>"]
    parts += axis(left, right, top, base)
    # legend, above the plot
    parts += [f"<rect x='{left}' y='20' width='14' height='14' rx='3' fill='{BLUE}'/>",
              text(left + 22, 32, 'Scripted player: changes on cue in five songs', 14, INK, 'start'),
              f"<rect x='{left}' y='42' width='14' height='14' rx='3' fill='{ORANGE}'/>",
              text(left + 22, 54, 'Learned policy: never-practised changes held (strict rule, 3 seeds)', 14, INK, 'start')]
    group_w, bar_w, gap = (right - left) / 2, 120, 4
    for i, (name, scripted, count) in enumerate(groups):
        centre = left + group_w * (i + .5)
        policy, (lo, hi) = rl[name]
        for j, (value, colour, label) in enumerate(((scripted, BLUE, count), (policy, ORANGE, f'{policy * 100:.0f}%'))):
            x = centre - bar_w - gap / 2 + j * (bar_w + gap)
            hgt = value * (base - top)
            parts.append(bar(x, base, bar_w, hgt, colour))
            ylab = base - hgt - 10
            if j == 1:                                   # 95% interval for the policy
                y_lo, y_hi = base - lo * (base - top), base - hi * (base - top)
                cx = x + bar_w / 2
                parts.append(f"<line x1='{cx}' x2='{cx}' y1='{y_lo:.1f}' y2='{y_hi:.1f}' stroke='{INK}' stroke-width='2'/>")
                parts += [f"<line x1='{cx - 8}' x2='{cx + 8}' y1='{y:.1f}' y2='{y:.1f}' stroke='{INK}' stroke-width='2'/>"
                          for y in (y_lo, y_hi)]
                ylab = min(ylab, y_hi - 10)
            parts.append(text(x + bar_w / 2, ylab, label if j == 0 else label, 15, INK, weight=600))
        parts.append(text(centre, base + 28, name, 15, INK))
    parts.append(text(left, h - 20, 'Different measures for the two players; the policy bars show 95% bootstrap intervals over chord changes.', 12, SOFT, 'start'))
    parts.append('</svg>')
    return '\n'.join(parts)


def chords_figure():
    w, h, left, right, top = 760, 230, 300, 660, 15
    rows = [('Open chords', 27, 29), ('Barre chords, hand as built', 1, 14),
            ('Barre chords, fingertip bends back', 6, 14)]
    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>",
             f"<rect width='{w}' height='{h}' fill='{SURFACE}'/>"]
    row_h, bar_h = 60, 30
    parts.append(f"<line x1='{left}' x2='{left}' y1='{top}' y2='{top + row_h * len(rows)}' stroke='{SOFT}' stroke-width='1.5'/>")
    for i, (name, k, n) in enumerate(rows):
        y = top + i * row_h + (row_h - bar_h) / 2
        length = k / n * (right - left)
        r = min(4, length)
        parts.append(f"<path d='M{left},{y:.1f} H{left + length - r:.1f} Q{left + length:.1f},{y:.1f} {left + length:.1f},{y + r:.1f} "
                     f"V{y + bar_h - r:.1f} Q{left + length:.1f},{y + bar_h:.1f} {left + length - r:.1f},{y + bar_h:.1f} H{left} Z' fill='{BLUE}'/>")
        parts.append(text(left - 12, y + bar_h / 2 + 5, name, 15, INK, 'end'))
        parts.append(text(left + length + 10, y + bar_h / 2 + 5, f'{k} of {n}', 15, INK, 'start', 600))
    parts.append(text(20, h - 12, 'Bar length is the share of chords; open chords pass a 60 s physics hold, the barre test is a static feasibility check.', 12, SOFT, 'start'))
    parts.append('</svg>')
    return '\n'.join(parts)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--rl', type=Path, help='rl_results.py --json output')
    a.add_argument('--out', type=Path, default=ROOT / 'docs/report/figures')
    a = a.parse_args()
    rl = RL_FALLBACK
    if a.rl:
        group = next(g for g in json.loads(a.rl.read_text())['groups'].values() if g['split'] == 'dev')
        rl = {('arm moves' if v == 'True' else 'no arm move'): (agg['held'][0], tuple(agg['ci']['interval']))
              for v, agg in group['by_arm_move'].items()}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'fig_arm_move.svg').write_text(arm_move_figure(rl), encoding='utf-8')
    (a.out / 'fig_chords.svg').write_text(chords_figure(), encoding='utf-8')
    print('Saved', a.out / 'fig_arm_move.svg', 'and', a.out / 'fig_chords.svg')


if __name__ == '__main__':
    main()
