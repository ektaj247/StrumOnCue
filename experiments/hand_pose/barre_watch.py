"""Watch a barre finger land, step by step: does it land flat and then tip, or never land flat?

Replays calibration's approach (reach 1 s, press 0.5 s, hold 5 s; strum/fretting.py)
for one barre chord at one hand placement and press depth, with the same planner
and options as the barre runs (step 53), and records every 5 ms:

  - the gap between the barre finger and each of its strings (closest of its
    segments; negative = pressing into the string), next to the gap the plan expects;
  - the force on each string (calibration's own rule: at least 0.01 N counts);
  - the finger's joint angles next to the planned ones.

Writes gap and force charts (SVG), end-view pictures at key moments and a page.
Read-only: nothing on disk changes except the output folder.

    .venv/Scripts/python experiments/hand_pose/barre_watch.py Dbarre --scene outputs/holds-human-barre-place-floor/Dbarre/scene.xml \
        --depth -0.75 --shift 15 --lift -25 --slide 6 --out outputs/hand-pose/barre/watch-Dbarre
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chords_last  # noqa: E402  (puts the repo root on sys.path; adds the chords before Am7/Dm7 too)

SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']        # dataviz categorical slots 1-4 (light surface)
JOINTS = ('J4', 'J3', 'J2', 'J1')
JOINT_WORDS = {'J4': 'knuckle sideways', 'J3': 'knuckle', 'J2': 'middle joint', 'J1': 'fingertip joint'}
FINGER_WORDS = {'FF': 'index', 'MF': 'middle', 'RF': 'ring', 'LF': 'little'}
SEGMENTS = {'distal': 'fingertip segment', 'middle': 'middle segment', 'proximal': 'base segment'}


def setup():
    """The barre runs' options (step 53): chords, barre, thumb, margins, avoid-palm, placement hand with judge."""
    chords_last.install()
    import barre
    barre.install()
    import idle_space
    idle_space.install_thumb()
    import press_offset
    press_offset.install_fret_margin(3.)
    press_offset.install_nut_margin(6.)
    import check_hand_pose
    check_hand_pose.AVOID_PALM = True
    from barre_place import PlaceHand
    import strum.fretting as fretting
    import strum.planner as planner

    class JudgedPlaceHand(PlaceHand):
        def __init__(self, m, p):
            super().__init__(m, p)
            self.judge = check_hand_pose.judge_for(self)

    fretting.Hand = planner.Hand = JudgedPlaceHand
    return fretting, JudgedPlaceHand


def chart(path, title, unit, times, series, phases, reference=None, zero_line=False):
    """A small line chart as SVG: one line per string, phase bands, optional dashed planned values."""
    w, h, left, right, top, bottom = 760, 300, 60, 120, 40, 40
    values = [v for s in series.values() for v in s] + [v for v in (reference or {}).values()]
    lo, hi = min(values + [0.]), max(values + [0.])
    pad = (hi - lo) * .08 or 1.
    lo, hi = lo - pad, hi + pad
    tx = lambda t: left + (t - times[0]) / (times[-1] - times[0]) * (w - left - right)
    ty = lambda v: top + (hi - v) / (hi - lo) * (h - top - bottom)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           'font-family="Segoe UI, Helvetica, Arial, sans-serif">',
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
           f'<text x="{left}" y="22" font-size="14" font-weight="600" fill="#1f1f1e">{title}</text>']
    for i, (name, start, end) in enumerate(phases):
        out.append(f'<rect x="{tx(start):.1f}" y="{top}" width="{tx(end) - tx(start):.1f}" height="{h - top - bottom}" '
                   f'fill="{"#f3f2ee" if i % 2 == 0 else "#ffffff"}"/>')
        out.append(f'<text x="{(tx(start) + tx(end)) / 2:.1f}" y="{top + 14}" font-size="11" text-anchor="middle" '
                   f'fill="#6b6a64">{name}</text>')
    for k in range(6):                                          # recessive grid and y labels
        v = lo + (hi - lo) * k / 5
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{ty(v):.1f}" y2="{ty(v):.1f}" stroke="#e4e3de" '
                   'stroke-width="1"/>')
        out.append(f'<text x="{left - 6}" y="{ty(v) + 4:.1f}" font-size="10" text-anchor="end" fill="#6b6a64">'
                   f'{v:.2f}</text>')
    if zero_line:
        out.append(f'<line x1="{left}" x2="{w - right}" y1="{ty(0):.1f}" y2="{ty(0):.1f}" stroke="#8a8980" '
                   'stroke-width="1"/>')
    out.append(f'<text x="14" y="{(top + h - bottom) / 2:.0f}" font-size="11" fill="#6b6a64" '
               f'transform="rotate(-90 14 {(top + h - bottom) / 2:.0f})" text-anchor="middle">{unit}</text>')
    for t in range(int(np.ceil(times[0])), int(times[-1]) + 1):
        out.append(f'<text x="{tx(t):.1f}" y="{h - bottom + 16}" font-size="10" text-anchor="middle" '
                   f'fill="#6b6a64">{t} s</text>')
    legend_y = top + 6
    for i, (name, ys) in enumerate(series.items()):
        colour = SERIES[i]
        points = ' '.join(f'{tx(t):.1f},{ty(v):.1f}' for t, v in zip(times, ys))
        out.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2" '
                   'stroke-linejoin="round"/>')
        if reference and name in reference:
            y = ty(reference[name])
            out.append(f'<line x1="{left}" x2="{w - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{colour}" '
                       'stroke-width="1.5" stroke-dasharray="5 4"/>')
        out.append(f'<line x1="{w - right + 12}" x2="{w - right + 30}" y1="{legend_y + 20 * i}" '
                   f'y2="{legend_y + 20 * i}" stroke="{colour}" stroke-width="3"/>')
        out.append(f'<text x="{w - right + 36}" y="{legend_y + 20 * i + 4}" font-size="12" fill="#1f1f1e">'
                   f'{name}</text>')
    if reference:
        y = legend_y + 20 * len(series) + 6
        out.append(f'<line x1="{w - right + 12}" x2="{w - right + 30}" y1="{y}" y2="{y}" stroke="#6b6a64" '
                   'stroke-width="1.5" stroke-dasharray="5 4"/>')
        out.append(f'<text x="{w - right + 36}" y="{y + 4}" font-size="11" fill="#6b6a64">planned</text>')
    out.append('</svg>')
    path.write_text('\n'.join(out), encoding='utf-8')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('chord')
    a.add_argument('--scene', type=Path, required=True, help='a calibration scene of this chord (its folder)')
    a.add_argument('--depth', type=float, default=-.75, help='press depth, mm')
    a.add_argument('--shift', type=float, required=True, help='hand placement across the neck, mm')
    a.add_argument('--lift', type=float, required=True, help='hand placement toward the strings, mm')
    a.add_argument('--slide', type=float, default=0., help='slide along the neck, mm')
    a.add_argument('--out', type=Path, required=True)
    a = a.parse_args()
    fretting, Hand = setup()
    import barre
    import barre_place
    from render_poses import write_png
    from strum.ukulele import CHORDS, profile

    summary = json.loads((a.scene.parent.parent / 'summary.json').read_text())
    record = summary['chords'][a.chord]
    fingering = record['fingering']
    p = profile(summary['profile'])
    assign = barre.group(fingering)
    finger, (strings, fret) = next((f, (barre.strings_of(v[0]), v[1])) for f, v in assign.items() if barre.is_barre(v))
    placement = (a.slide / 1000, (0., 0.), a.shift / 1000, a.lift / 1000)

    def only_this(self, assignment, depth):                   # skip the 8-minute search: use the given placement
        return [self.try_pose(assignment, depth, *placement)]
    barre_place.PlaceHand.search = only_this

    m, d = fretting.load(a.scene)
    hand = Hand(m, p)
    press, pads, errors = hand.press_pose(assign, a.depth / 1000)
    keys = [hand.command(hand.rest), hand.command(hand.hover_pose(assign, pads)), hand.command(press)]
    segs = {s: m.geom(f'lh_{finger.lower()}{s}_geom_1').id for s in SEGMENTS}
    string_ids = {s: m.geom('string_' + s).id for s in strings}
    joints = {j: m.joint(f'lh_{finger}{j}').qposadr[0] for j in JOINTS}

    def gaps():
        out = {}
        for s, g in string_ids.items():
            best = min((mujoco.mj_geomDistance(m, d, seg, g, .05, None), name) for name, seg in segs.items())
            out[s] = best
        return out

    d.qpos[:] = press
    mujoco.mj_forward(m, d)
    planned_gap = {s: v[0] * 1000 for s, v in gaps().items()}
    planned_seg = {s: v[1] for s, v in gaps().items()}
    planned_joint = {j: float(np.degrees(press[adr])) for j, adr in joints.items()}

    # Rendering: the end view (down the neck), zoomed on the barre's fret.
    m.vis.global_.offwidth, m.vis.global_.offheight = 800, 600
    renderer = mujoco.Renderer(m, 600, 800)
    cam = mujoco.MjvCamera()
    u = m.body('ukulele').id
    from strum.ukulele import fret_positions
    edges = [0.] + fret_positions(p.scale_length, p.n_frets)
    x_mid = (edges[fret - 1] + edges[fret]) / 2

    def picture(name):
        mujoco.mj_forward(m, d)
        cam.lookat[:] = d.xpos[u] + d.xmat[u].reshape(3, 3) @ [x_mid, 0., 0.]
        cam.distance, cam.azimuth, cam.elevation = .09, 0., -3.
        renderer.update_scene(d, cam)
        write_png(a.out / name, np.ascontiguousarray(np.rot90(renderer.render(), 1)))
        return name

    a.out.mkdir(parents=True, exist_ok=True)
    pictures = [('planned press pose (no physics)', picture('0_planned.png'))]
    d.qpos[:] = hand.rest
    d.qvel[:] = 0
    d.ctrl[:] = keys[0]
    mujoco.mj_forward(m, d)
    rows, t0, phases, moments = [], 0., [], {}
    for name, seconds, i, j in [('reach', fretting.TIMES['move'], 0, 1), ('press', fretting.TIMES['press'], 1, 2),
                                ('hold', fretting.TIMES['hold'], 2, 2)]:
        steps = int(round(seconds / m.opt.timestep))
        for step in range(steps):
            u_ = (step + 1) / steps
            blend = u_ * u_ * (3 - 2 * u_)
            d.ctrl[:] = (1 - blend) * keys[i] + blend * keys[j]
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if step % 5 == 0 or step == steps - 1:
                forces, _, _ = fretting.contact_forces(m, d, p, fingering)
                g = gaps()
                rows.append({'t': float(d.time), 'phase': name,
                             **{f'gap_{s}': v[0] * 1000 for s, v in g.items()},
                             **{f'seg_{s}': v[1] for s, v in g.items()},
                             **{f'force_{s}': forces.get(s, 0.) for s in strings},
                             **{f'joint_{k}': float(np.degrees(d.qpos[adr])) for k, adr in joints.items()}})
            if name == 'press' and step == steps // 2:
                pictures.append(('halfway through the press (0.25 s)', picture('2_mid_press.png')))
        phases.append((name, t0, float(d.time)))
        t0 = float(d.time)
        if name == 'reach':
            pictures.append(('end of reach: hovering above the strings', picture('1_hover.png')))
        if name == 'press':
            pictures.append(('end of press: full press commanded', picture('3_end_press.png')))
    pictures.append(('end of the 5 s hold', picture('4_end_hold.png')))
    renderer.close()

    times = [r['t'] for r in rows]
    chart(a.out / 'gaps.svg', f'{a.chord}: gap between the barre finger and each string', 'gap, mm (below 0 = pressing in)',
          times, {f'{s} string': [r[f'gap_{s}'] for r in rows] for s in strings}, phases,
          reference={f'{s} string': planned_gap[s] for s in strings}, zero_line=True)
    chart(a.out / 'forces.svg', f'{a.chord}: force on each string (sounds at 0.01 N or more)', 'force, N', times,
          {f'{s} string': [r[f'force_{s}'] for r in rows] for s in strings}, phases)
    chart(a.out / 'joints.svg', f'{a.chord}: barre finger joint angles', 'angle, degrees', times,
          {JOINT_WORDS[j]: [r[f'joint_{j}'] for r in rows] for j in JOINTS}, phases,
          reference={JOINT_WORDS[j]: planned_joint[j] for j in JOINTS})
    (a.out / 'trace.json').write_text(json.dumps({'planned_gap_mm': planned_gap, 'planned_segment': planned_seg,
                                                  'planned_joint_deg': planned_joint, 'ik_error_mm': errors,
                                                  'rows': rows}, indent=1))

    def at(t):
        return min(rows, key=lambda r: abs(r['t'] - t))
    end_press, end_hold = phases[1][2], phases[2][2]
    table = ['| Moment | ' + ' | '.join(f'{s}: gap mm (segment) / force N' for s in strings) + ' | '
             + ' | '.join(JOINT_WORDS[j] for j in JOINTS) + ' |',
             '|---|' + '---|' * (len(strings) + len(JOINTS))]
    table.append('| **planned** | ' + ' | '.join(f'{planned_gap[s]:+.2f} ({SEGMENTS[planned_seg[s]]}) / -'
                                                  for s in strings) + ' | '
                 + ' | '.join(f'{planned_joint[j]:.1f}°' for j in JOINTS) + ' |')
    for label, t in [('end of reach', phases[0][2]), ('mid press', (phases[1][1] + end_press) / 2),
                     ('end of press', end_press), ('0.5 s into hold', end_press + .5), ('end of hold', end_hold)]:
        r = at(t)
        table.append(f'| {label} ({r["t"]:.2f} s) | ' + ' | '.join(
            f'{r[f"gap_{s}"]:+.2f} ({SEGMENTS[r[f"seg_{s}"]]}) / {r[f"force_{s}"]:.2f}' for s in strings) + ' | '
            + ' | '.join(f'{r[f"joint_{j}"]:.1f}°' for j in JOINTS) + ' |')
    page = [f'# Watching {a.chord} land', '',
            f'The {FINGER_WORDS[finger]} finger lies across strings '
            f'{" ".join(strings)} at fret {fret}. Hand placement {a.shift:+.0f} mm across, {a.lift:+.0f} mm toward '
            f'the strings, slide {a.slide:+.0f} mm; press depth {a.depth:+.2f} mm; planned reach miss '
            f'{max(errors.values()):.2f} mm. Gap: shortest distance from any segment of the finger to the string; '
            'below zero the finger is pressing into it. Dashed lines: what the plan expects.', '',
            '![gaps](gaps.svg)', '', '![forces](forces.svg)', '', '![joints](joints.svg)', '', *table, '',
            '## Pictures (end view: looking down the neck from the headstock, fretboard facing left)', '']
    for caption, name in pictures:
        page += [f'**{caption}**', '', f'![{caption}]({name})', '']
    (a.out / 'watch.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', a.out / 'watch.md')


if __name__ == '__main__':
    main()
