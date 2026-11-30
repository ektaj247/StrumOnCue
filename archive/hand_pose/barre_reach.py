"""Can a barre finger lie palm side down across its strings if the forearm is placed differently?

For one chord, moves the forearm from the best pose across the neck (instrument y,
toward the A side is +) and away from the fretboard (instrument z, out of the
fretboard is +), and reports the barre finger's miss (barre.barre_ik: pressing
segments on their strings, palm side down, open strings clear) at each offset.
Kinematics only.

    .venv/Scripts/python experiments/hand_pose/barre_reach.py Bbm --seed outputs/hand-pose/seed-new-slide-gravity
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import barre  # noqa: E402
import check_hand_pose as chp  # noqa: E402
import press_offset  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument('chord')
    a.add_argument('--seed', type=Path, required=True)
    a.add_argument('--out', type=Path, default=chp.ROOT / 'outputs/hand-pose/barre/reach')
    a.add_argument('--steps', type=float, nargs='*', default=[-30, -20, -10, 0, 10, 20, 30])
    a = a.parse_args()
    barre.install()
    press_offset.install_fret_margin(3)
    press_offset.install_nut_margin(6)
    chp.SEEDS = a.seed.resolve()
    run = a.out / a.chord.replace('#', 'sharp')
    run.mkdir(parents=True, exist_ok=True)
    c = chp.Checker(chp.make_base_scene(run))
    best = json.loads((chp.ROOT / 'outputs/hand-pose/20261121-021900/best.json').read_text())
    pos, quat = c.pose(np.array([best[n] for n in chp.NAMES]))
    assign = barre.group(c.chords[a.chord]['fingering'])
    hand = c.hands['planner']
    rows = []
    for dy in a.steps:
        for dz in a.steps:
            c.m.body_pos[c.forearm] = pos + c.u_rot @ (np.array([0., dy, dz]) / 1000)
            c.m.body_quat[c.forearm] = quat
            _, _, errors = hand.press_pose(assign, chp.DEPTH)
            worst = {f: round(float(e), 2) for f, e in errors.items()}
            rows.append((max(errors.values()), dy, dz, worst))
            print(f'dy {dy:+4.0f} mm  dz {dz:+4.0f} mm  miss {max(errors.values()):6.2f} mm  {worst}', flush=True)
    rows.sort(key=lambda r: r[0])
    print('\nBest offsets:')
    for miss, dy, dz, worst in rows[:5]:
        print(f'  dy {dy:+4.0f} mm  dz {dz:+4.0f} mm  miss {miss:6.2f} mm  {worst}')
    (run / 'reach.json').write_text(json.dumps([{'miss_mm': r[0], 'dy_mm': r[1], 'dz_mm': r[2], 'per_finger': r[3]}
                                                for r in rows], indent=2))


if __name__ == '__main__':
    main()
