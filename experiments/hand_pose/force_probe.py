"""How hard can this hand press? Push each calibrated chord's pressing fingers further and measure.

For each chord: hold the calibrated command 1 s, then add `step` rad to the knuckle (J3) and twice that to the
coupled fingertip tendon (J0) of every pressing finger, hold 0.5 s, and record the force on each target string
(strict rule's bookkeeping), unwanted contact, and whether the chord still sounds right (sound rule).

    .venv/Scripts/python experiments/hand_pose/force_probe.py [chords ...] [--steps 0 .1 .2 .3 .4 .6 .8]
writes outputs/force-probe/summary.json and prints one line per chord and step.
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import barre  # noqa: E402
import sound_rule  # noqa: E402
from strum.ukulele import fret_positions, profile  # noqa: E402

FROZEN = ROOT / 'outputs/holds-final'


def probe(chord, steps):
    summary = json.loads((FROZEN / 'summary.json').read_text())
    fingering = summary['chords'][chord]['fingering']
    p = profile(summary['profile'])
    m = mujoco.MjModel.from_xml_path(str(FROZEN / chord / 'scene.xml'))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    base = d.ctrl.copy()
    edges = [0.] + fret_positions(p.scale_length, p.n_frets)
    uke = m.body('ukulele').id
    string_ids = {m.geom('string_' + s).id: s for s in sound_rule.STRINGS}
    hand = {g: m.body(int(m.geom_bodyid[g])).name.removeprefix('lh_') for g in range(m.ngeom)
            if m.body(int(m.geom_bodyid[g])).name.startswith('lh_')}
    target = {s: 0 for s in sound_rule.STRINGS} | {s: n for _, s, n in fingering}
    knuckle = [m.actuator(f'lh_A_{f}J3').id for f, _, _ in fingering]
    tip = [m.actuator(f'lh_A_{f}J0').id for f, _, _ in fingering]
    rows = []
    for k, step in enumerate(steps):
        d.ctrl[:] = base
        d.ctrl[knuckle] = np.clip(base[knuckle] + step, *m.actuator_ctrlrange[knuckle].T)
        d.ctrl[tip] = np.clip(base[tip] + 2 * step, *m.actuator_ctrlrange[tip].T)
        for _ in range(int((1. if k == 0 else .5) / m.opt.timestep)):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        forces, unwanted, _ = barre.contact_forces(m, d, p, fingering)
        sounds = sound_rule.sounding(m, d, p, edges, uke, string_ids, hand)
        right = all(sounds[s][0] == target[s] for s in sound_rule.STRINGS)
        rows.append({'step_rad': step, 'press_N': {s: round(float(f), 3) for s, f in forces.items()},
                     'weakest_N': round(float(min(forces.values())), 3), 'unwanted_N': round(float(unwanted), 3),
                     'sounds_right': right})
        print(f"{chord:6s} +{step:.2f} rad  weakest {rows[-1]['weakest_N']:.3f} N  "
              f"presses {rows[-1]['press_N']}  unwanted {rows[-1]['unwanted_N']:.3f} N  "
              f"{'sounds right' if right else 'WRONG'}", flush=True)
    ok = [r for r in rows if r['sounds_right']]
    return {'fingering': fingering, 'rows': rows,
            'max_weakest_sounding_N': max((r['weakest_N'] for r in ok), default=None)}


def main():
    a = argparse.ArgumentParser()
    a.add_argument('chords', nargs='*', default=['C', 'Am', 'G', 'Em7', 'Dm7', 'F', 'A7', 'E7'])
    a.add_argument('--steps', type=float, nargs='+', default=[0., .1, .2, .3, .4, .6, .8])
    a = a.parse_args()
    out = ROOT / 'outputs/force-probe'
    out.mkdir(parents=True, exist_ok=True)
    result = {c: probe(c, a.steps) for c in a.chords}
    (out / 'summary.json').write_text(json.dumps(result, indent=1) + '\n')
    print('Saved', out / 'summary.json')
    for c, r in result.items():
        print(f"{c:6s} strongest press that still sounds right: {r['max_weakest_sounding_N']} N")


if __name__ == '__main__':
    main()
