"""RL chord table and chord-change split for the human-like setup (2026-11-29).

Two steps, both runnable without mjlab:

    python -m strum.rl_table split  [--output manifests/rl_split_v2.json]
    python -m strum.rl_table export [--output assets/rl_chords_v2.json]

split: labels every directed change among the RL chords by structure (fingers
kept in place, fingers that move or land, fingers that lift, arm move yes/no)
and holds out, inside each structure group of five or more changes, 10% as the
final held-out test and 10% as a development set. Every held-out change
therefore has training changes of exactly its kind. Choose it once, before any
change is run; the export refuses a split made for other chords.

export: reads the frozen table (outputs/holds-final), settles each chord's
calibrated hold natively, checks the chord is still held, and writes what the
RL task needs: per chord the settled joint state, the full holding command
(fingers, thumb, wrist and arm), and where each fretting pad sits; plus the
hand scene the RL entity is built from and the split.

RL chords: the 28 frozen chords minus Am7 (open strings: no finger to place)
and Dsus2barre (one finger on two strings; the contact rules assume one
fingertip per string). Decided by the user 2026-11-29.
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'outputs/holds-final'
SPLIT = ROOT / 'manifests/rl_split_v2.json'
TABLE = ROOT / 'assets/rl_chords_v2.json'
EXCLUDED = {'Am7': 'no fretted string', 'Dsus2barre': 'barre (one finger on two strings)'}
STRINGS = ('G', 'C', 'E', 'A')
FINGERS = ('FF', 'MF', 'RF', 'LF')
ARM = ('lh_A_slide', 'lh_A_shift', 'lh_A_lift', 'lh_A_WRJ1', 'lh_A_WRJ2')
SLIDE_MOVE, WRIST_MOVE = .001, .02     # same arm-move rule as benchmark v2 (song_player.py)
SEED = 20261129
SETTLE_S = 1.
FORCE = .01                             # N, the benchmark contact threshold


def frozen_summary():
    return json.loads((FROZEN / 'summary.json').read_text())


def rl_chords(summary):
    return [c for c, v in summary['chords'].items() if v.get('accepted') and c not in EXCLUDED]


def frets(fingering):
    """Fret per string G, C, E, A (0 = open)."""
    return [max([n for _, s, n in fingering if s == string], default=0) for string in STRINGS]


def keyframe(chord):
    key = ET.parse(FROZEN / chord / 'scene.xml').getroot().find('keyframe/key')
    return ([float(x) for x in key.get('qpos').split()], [float(x) for x in key.get('ctrl').split()])


def arm_commands(chord, actuators):
    _, ctrl = keyframe(chord)
    return {name: ctrl[actuators.index(name)] for name in ARM}


def structure(a, b, fingering, arm):
    """(kept, moved or placed, lifted, arm move) for the change a -> b."""
    fa = {f: (s, n) for f, s, n in fingering[a]}
    fb = {f: (s, n) for f, s, n in fingering[b]}
    kept = sum(f in fb and fa[f] == fb[f] for f in fa)
    moving = sum(f in fa and fa[f] != fb[f] for f in fb) + sum(f not in fa for f in fb)
    lifted = sum(f not in fb for f in fa)
    moves = any(abs(arm[a][k] - arm[b][k]) > (WRIST_MOVE if 'WRJ' in k else SLIDE_MOVE) for k in ARM)
    return kept, moving, lifted, moves


def make_split(a):
    summary = frozen_summary()
    chords = rl_chords(summary)
    m = mujoco.MjModel.from_xml_path(str(FROZEN / chords[0] / 'scene.xml'))
    actuators = [m.actuator(i).name for i in range(m.nu)]
    fingering = {c: summary['chords'][c]['fingering'] for c in chords}
    arm = {c: arm_commands(c, actuators) for c in chords}
    groups = defaultdict(list)
    for x in chords:
        for y in chords:
            if x != y:
                groups[structure(x, y, fingering, arm)].append((x, y))
    rng = random.Random(SEED)
    split = {}
    for key in sorted(groups):
        members = sorted(groups[key])
        rng.shuffle(members)
        n = len(members)
        k = max(1, round(.1 * n)) if n >= 5 else 0
        for i, pair in enumerate(members):
            split[pair] = 'heldout' if i < k else 'dev' if i < 2 * k else 'train'
    changes = [{'source': x, 'target': y, 'kept': g[0], 'moving': g[1], 'lifted': g[2], 'arm_move': g[3],
                'split': split[(x, y)]} for g in sorted(groups) for x, y in sorted(groups[g])]
    counts = Counter(c['split'] for c in changes)
    manifest = {
        'schema': 1, 'made': '2026-11-29', 'seed': SEED,
        'rule': ('Directed changes among the RL chords, labelled by structure (kept, moving, lifted, arm_move). '
                 'In each structure group of 5 or more changes, 10% (at least one) are the final held-out test '
                 'and as many again the development set; smaller groups train only. '
                 'Run heldout once, after the training setup is frozen; dev may be scored repeatedly.'),
        'arm_move_rule': f'slide, shift or lift over {SLIDE_MOVE * 1000:g} mm, or a wrist turn over {WRIST_MOVE} rad',
        'excluded_chords': EXCLUDED,
        'chords': {c: {'frets': frets(fingering[c]), 'fingering': fingering[c]} for c in chords},
        'counts': dict(sorted(counts.items())),
        'changes': changes,
    }
    a.output.write_text(json.dumps(manifest, indent=1) + '\n')
    print(f"Wrote {a.output}: {len(chords)} chords, {len(changes)} changes, {dict(counts)}, "
          f"{len(groups)} structure groups")


def contacts(m, d, fingering, edges, uke):
    """(held, unwanted pairs) under the benchmark rule, measured natively."""
    want = {(f.lower(), s): n for f, s, n in fingering}
    pressing, unwanted = set(), []
    rot, origin = d.xmat[uke].reshape(3, 3), d.xpos[uke]
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        mujoco.mj_contactForce(m, d, i, f6)
        if f6[0] < FORCE:
            continue
        bodies = [m.body(m.geom_bodyid[g]).name for g in c.geom]
        geoms = [m.geom(g).name for g in c.geom]
        x = (rot.T @ (c.pos - origin))[0]
        fret = int(np.searchsorted(edges, x))
        ok = False
        for hb, other in ((bodies[0], geoms[1]), (bodies[1], geoms[0])):
            finger = hb[3:5] if hb.endswith('distal') else None
            if finger and other.startswith('string_') and want.get((finger, other[7:])) == fret:
                pressing.add((finger, other[7:]))
                ok = True
            elif finger and other == 'neck' and fret in [n for (f, _), n in want.items() if f == finger]:
                ok = True
        if not ok:
            unwanted.append(f'{bodies[0]}-{bodies[1]} {f6[0]:.3f} N')
    return pressing == set(want), unwanted


def export(a):
    summary = frozen_summary()
    chords = rl_chords(summary)
    split = json.loads(a.split.read_text())
    if sorted(split['chords']) != sorted(chords):
        raise ValueError('Split was made for other chords; remake it before any change is run')
    p = summary['parameters']
    scene = FROZEN / chords[0] / 'scene.xml'
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    actuators = [m.actuator(i).name for i in range(m.nu)]
    targets = []
    for i in range(m.nu):
        kind = mujoco.mjtObj.mjOBJ_JOINT if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else mujoco.mjtObj.mjOBJ_TENDON
        targets.append(mujoco.mj_id2name(m, kind, int(m.actuator_trnid[i, 0])))
    uke = m.body('ukulele').id
    pad = m.site_pos[m.site('ring_surface_reference').id].copy()
    mujoco.mj_forward(m, d)
    mount = ET.parse(scene).getroot().find("worldbody/body[@name='lh_forearm']")
    from .ukulele import fret_positions
    edges = [0.] + fret_positions(p['scale_length'], p['n_frets'])
    table = {
        'schema': 2, 'made_from': FROZEN.relative_to(ROOT).as_posix(), 'mujoco_version': mujoco.__version__,
        'profile': summary['profile'], 'parameters': p, 'fretboard_rule': summary['fretboard_rule'],
        'fingertip_pad': summary['fingertip_pad'], 'string_names': list(STRINGS), 'fingers': list(FINGERS),
        'fret_edges': edges, 'gravity': [float(x) for x in m.opt.gravity],
        'hand_scene': scene.relative_to(ROOT).as_posix(),
        'hand_scene_sha256': hashlib.sha256(scene.read_bytes()).hexdigest(),
        'joint_names': [m.joint(i).name for i in range(m.njnt)], 'actuator_names': actuators,
        'actuator_targets': targets,
        'mount': {'pos': [float(x) for x in mount.get('pos').split()], 'quat': [float(x) for x in mount.get('quat').split()]},
        'ukulele_pos': [float(x) for x in d.xpos[uke]], 'pad_offset': [float(x) for x in pad],
        'split_manifest': a.split.relative_to(ROOT).as_posix(),
        'split_sha256': hashlib.sha256(a.split.read_bytes()).hexdigest(),
        'transitions': {name: [[c['source'], c['target']] for c in split['changes'] if c['split'] == name]
                        for name in ('train', 'dev', 'heldout')},
        'chords': {}}
    for chord in chords:
        path = FROZEN / chord / 'scene.xml'
        if hashlib.sha256(path.read_bytes()).hexdigest() != summary['chords'][chord]['scene_sha256']:
            raise ValueError('Scene changed since the table was frozen: ' + chord)
        qpos, ctrl = keyframe(chord)
        d = mujoco.MjData(m)
        d.qpos[:], d.ctrl[:] = qpos, ctrl
        mujoco.mj_forward(m, d)
        for _ in range(int(SETTLE_S / m.opt.timestep)):
            mujoco.mj_step(m, d)
        fingering = summary['chords'][chord]['fingering']
        held, unwanted = contacts(m, d, fingering, edges, uke)
        if not held or unwanted:
            raise ValueError(f'{chord} not held after settling: unwanted {unwanted}')
        rot, origin = d.xmat[uke].reshape(3, 3), d.xpos[uke]
        pads = {}
        for finger, _, _ in fingering:
            body = m.body(f'lh_{finger.lower()}distal').id
            point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ pad
            pads[finger] = [float(x) for x in rot.T @ (point - origin)]
        table['chords'][chord] = {'frets': frets(fingering), 'fingering': fingering,
                                  'qpos': d.qpos.tolist(), 'ctrl': list(ctrl), 'pads': pads,
                                  'scene_sha256': summary['chords'][chord]['scene_sha256']}
        print(f'{chord:6s} held after {SETTLE_S:g} s, pads {sorted(pads)}', flush=True)
    a.output.write_text(json.dumps(table, indent=1) + '\n')
    print(f"Wrote {a.output}: {len(chords)} chords; changes "
          f"{ {k: len(v) for k, v in table['transitions'].items()} }")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    s = sub.add_parser('split')
    s.add_argument('--output', type=Path, default=SPLIT)
    e = sub.add_parser('export')
    e.add_argument('--split', type=Path, default=SPLIT)
    e.add_argument('--output', type=Path, default=TABLE)
    a = parser.parse_args()
    if a.step == 'split':
        if a.output.exists():
            raise SystemExit(f'{a.output} exists: the split is chosen once. Delete it only if no change has been run.')
        make_split(a)
    else:
        export(a)


if __name__ == '__main__':
    main()
