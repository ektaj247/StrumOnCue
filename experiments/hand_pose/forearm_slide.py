"""Let the fretting forearm slide along the neck (per chord now, for a capo later).

The project's left forearm is fixed: one mount pose for every chord. Here the
forearm body gets a slide joint along the ukulele's neck (x) with a position
motor, range -15 mm (toward the nut) to +120 mm (toward the body), enough for
small per-chord shifts now and for chord shapes moved up by a capo at fret 5
later. The mount pose itself is unchanged, so calibration's same-mount check
still holds.

  make_seed(source, output)  copies a seed folder and adds the slide to every
                             chord file (joint, motor, and the keyframe's extra
                             position and control entries).
  SlideHand                  WristHand plus a per-chord slide offset. A chord
                             that works with no slide and a straight wrist keeps
                             them. Otherwise it tries sliding with a straight
                             wrist, then sliding with wrist tilt, and keeps the
                             clean option with the least movement.

Defined here only; strum/ and assets/ are not changed.
"""
import itertools
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from wrist_tilt import BENDS, REACHED_MM, TILTS, WristHand  # noqa: E402  (puts the repo root on sys.path)
from strum.planner import Hand  # noqa: E402

RANGE = (-.015, .12)
OFFSETS = np.round(np.arange(-.015, .0301, .003), 4)      # searched per chord, metres
SLIDE_KP, SLIDE_KV = 3000., 150.
WIRE_MARGIN_MM = 1.5                                         # a moved chord's fingertips stay this far from fret wires


def make_seed(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for f in sorted(source.glob('x_30-*.xml')):
        root = ET.parse(f).getroot()
        comp = root.find('compiler')
        assets = (source / comp.get('meshdir', '')).resolve()
        comp.set('meshdir', os.path.relpath(assets, output))
        forearm = root.find("worldbody/body[@name='lh_forearm']")
        quat = np.array(forearm.get('quat').split(), dtype=float)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        axis = rot.reshape(3, 3).T @ np.array([1., 0., 0.])   # the neck's direction, in the forearm frame
        # The ukulele body has no rotation in these scenes, so its x is the world x.
        forearm.insert(0, ET.Element('joint', name='lh_slide', type='slide', pos='0 0 0',
                                     axis=' '.join(f'{v:.9g}' for v in axis),
                                     range=f'{RANGE[0]} {RANGE[1]}', damping='20', armature='.05'))
        # Once the forearm can move, MuJoCo checks it against the floor, which the human-like forearm
        # passes through in this flat calibration scene. The floor plays no part in playing, so skip that pair.
        contact = root.find('contact')
        if contact is None:
            contact = ET.Element('contact')
            root.insert(list(root).index(root.find('actuator')), contact)
        ET.SubElement(contact, 'exclude', body1='world', body2='lh_forearm')
        ET.SubElement(root.find('actuator'), 'position', name='lh_A_slide', joint='lh_slide', kp=str(SLIDE_KP),
                      kv=str(SLIDE_KV), ctrlrange=f'{RANGE[0]} {RANGE[1]}', forcerange='-150 150')
        # The slide is the first joint in the tree and the last actuator: extend the keyframe to match.
        for key in root.findall('keyframe/key'):
            for field, where in (('qpos', 0), ('qvel', 0), ('ctrl', None)):
                if key.get(field) is not None:
                    values = key.get(field).split()
                    values.insert(len(values) if where is None else where, '0')
                    key.set(field, ' '.join(values))
        ET.ElementTree(root).write(output / f.name)
    shutil.copy2(source / 'summary.json', output / 'summary.json')
    return output


class SlideHand(WristHand):
    def __init__(self, m, p):
        super().__init__(m, p)
        self.slide_adr = int(m.joint('lh_slide').qposadr[0])
        self.slide = {}

    def with_pose(self, offset, angles):
        rest = self.with_wrist(angles)
        rest[self.slide_adr] = offset
        return rest

    def press_pose(self, assignment, depth):
        key = frozenset(assignment.items())
        straight = (0., 0.)
        candidates = ([(0., straight)]
                      + [(o, straight) for o in sorted(OFFSETS, key=abs) if o != 0]
                      + [(o, a) for o in sorted(OFFSETS, key=abs) for a in itertools.product(BENDS[::2], TILTS[::2])])
        best = None
        for offset, angles in candidates:
            self.rest = self.with_pose(offset, angles)
            q, _, errors = Hand.press_pose(self, assignment, depth)
            miss = max(errors.values(), default=0.)
            problems, room = self.judge(assignment, q, True) if self.judge and miss <= REACHED_MM else (0, 0.)
            moved = (offset, angles) != (0., straight)
            # A chord that works unmoved keeps its pose (it passed physics that way). A moved pose must also
            # keep every pressing fingertip at least WIRE_MARGIN_MM inside its fret, so it cannot settle over a wire.
            tight = moved and room < WIRE_MARGIN_MM
            score = (miss > REACHED_MM, problems, tight, abs(offset) * 1000 + abs(angles[0]) + abs(angles[1]), miss)
            if best is None or score < best[0]:
                best = (score, offset, angles)
            if miss <= REACHED_MM and problems == 0 and not tight:
                break                                    # candidates are ordered by how much they move
        _, offset, angles = best
        self.slide[key], self.wrist[key] = offset, angles
        self.rest = self.with_pose(offset, angles)
        q, pads, errors = super(WristHand, self).press_pose(assignment, depth)   # idle fingers make room
        self.rest = self.neutral.copy()
        return q, pads, errors

    def hover_pose(self, assignment, pads, base=None):
        key = frozenset(assignment.items())
        if key in self.slide and base is None:
            self.rest = self.with_pose(self.slide[key], self.wrist[key])
            try:
                return super(WristHand, self).hover_pose(assignment, pads, base)
            finally:
                self.rest = self.neutral.copy()
        return super(WristHand, self).hover_pose(assignment, pads, base)


if __name__ == '__main__':
    print('wrote', make_seed(sys.argv[1], sys.argv[2]))
