"""Barre chords get their own hand placement (user, 2026-11-22).

To press with the palm side of a finger lying flat across the strings, the
knuckles must come up beside the neck, about level with the fretboard; from the
open-chord grip they sit under and behind the neck (hand-pose log, step 48).
Players drop the wrist for a barre. Here the forearm gets two more slide joints,
beside the slide along the neck:

  lh_shift  across the neck (instrument y; + toward the A string), +-30 mm
  lh_lift   toward or away from the fretboard (instrument z; + toward the strings, - further behind the neck), +-30 mm

(30 mm is the user's limit.) Chords without a barre finger never use them, so
their poses are unchanged. For a barre chord the hand searches a coarse grid of
placements, then refines the best ones with the slide along the neck and wrist
tilt, judged like the static check. If no placement works with the barre's
specified pressing segments, it tries the other split (fingertip segment alone
<-> fingertip and middle segments; allowed by the user) and records which.

  make_seed(source, output)   copies a seed made by forearm_slide.make_seed and adds the two joints and motors.
  remove_floor(source, output) copies a seed without the floor plane (see below).

The floor plane: calibration's flat scene has the ukulele on its back with a floor at z = 0, 124 mm below the
strings; gravity is turned to the upright scene's down (toward the A string), so in the upright picture the floor
is a wall behind the ukulele and holds nothing up (hands and ukulele are fixed in space). At rest the wrist is only 0.9 mm above it, and the first barre physics run
(holds-human-barre-place, 2026-11-22) failed every chord because a negative lift pushed the wrist into it
(about 56 N, no string ever touched). The floor was first lowered 100 mm (holds-human-barre-place-floor); since
2026-11-23 it is removed (user's decision: it has no purpose in any physics scene). make_seed removes it too; the
static check also counts any hand contact with a floor, should a scene still have one.
  PlaceHand                   SlideHand plus the placement search for barre chords.
"""
import itertools
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import barre  # noqa: E402
from forearm_slide import OFFSETS, SLIDE_KP, SLIDE_KV, WIRE_MARGIN_MM, SlideHand  # noqa: E402
from strum.planner import Hand  # noqa: E402
from wrist_tilt import BENDS, REACHED_MM, TILTS  # noqa: E402

LIMIT = .030
COARSE = np.round(np.arange(-.03, .0301, .01), 3)             # placement grid per axis, metres
FINE = (-.005, 0., .005)                                      # refinement around the best coarse placements
KEEP = 3                                                      # coarse placements refined
SLIDES = np.round(np.arange(-.006, .0061, .003), 4)           # slide along the neck tried during refinement
ANGLES = [(0., 0.)] + list(itertools.product(BENDS[::7], TILTS[::7]))

# One search per chord (2026-11-23). Calibration builds a new hand for every press depth it tries, so the search
# (about 8 minutes) used to run again for each of up to 7 depths. Now the first call searches and keeps the TOP
# best distinct placements here; later calls reuse them. With CYCLE set (fretting_with_space.py --barre-tries N
# sets it to the number of press depths and repeats the depth list N times), calibration tries placement 0 at
# every depth, then placement 1, and so on; with CYCLE = 0 (static check) the best placement is always used.
TOP = 3
CYCLE = 0
CACHE = {}           # chord -> (pressing parts used, [(score, placement, warm starts), ...] best first)
CALLS = {}           # chord -> press_pose calls so far


def make_seed(source, output):
    """Add lh_shift and lh_lift (forearm slides across and out of the fretboard) after lh_slide in every chord file."""
    import mujoco
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for f in sorted(source.glob('x_30-*.xml')):
        root = ET.parse(f).getroot()
        comp = root.find('compiler')
        comp.set('meshdir', os.path.relpath((source / comp.get('meshdir', '')).resolve(), output).replace(os.sep, '/'))
        forearm = root.find("worldbody/body[@name='lh_forearm']")
        quat = np.array(forearm.get('quat').split(), dtype=float)
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, quat)
        rot = rot.reshape(3, 3)
        slide = forearm.find("joint[@name='lh_slide']")
        if slide is None:
            raise ValueError(f'{f.name}: needs a seed from forearm_slide.make_seed')
        at = list(forearm).index(slide) + 1
        for i, (name, world_axis) in enumerate((('lh_shift', [0., 1., 0.]), ('lh_lift', [0., 0., 1.]))):
            axis = rot.T @ np.array(world_axis)          # the ukulele has no rotation in these scenes
            forearm.insert(at + i, ET.Element('joint', name=name, type='slide', pos='0 0 0',
                                              axis=' '.join(f'{v:.9g}' for v in axis),
                                              range=f'{-LIMIT} {LIMIT}', damping='20', armature='.05'))
            ET.SubElement(root.find('actuator'), 'position', name=f'lh_A_{name[3:]}', joint=name, kp=str(SLIDE_KP),
                          kv=str(SLIDE_KV), ctrlrange=f'{-LIMIT} {LIMIT}', forcerange='-150 150')
        # qpos/qvel: the slide is entry 0, the two new joints follow it; ctrl: two new actuators at the end.
        for key in root.findall('keyframe/key'):
            for field in ('qpos', 'qvel'):
                if key.get(field) is not None:
                    values = key.get(field).split()
                    values[1:1] = ['0', '0']
                    key.set(field, ' '.join(values))
            if key.get('ctrl') is not None:
                key.set('ctrl', key.get('ctrl') + ' 0 0')
        drop_floor(root)
        ET.ElementTree(root).write(output / f.name)
    shutil.copy2(source / 'summary.json', output / 'summary.json')
    return output


def drop_floor(root):
    """Remove the floor plane: it holds nothing (hands and ukulele are fixed in space; gravity is turned)."""
    world = root.find('worldbody')
    ground = world.find("geom[@name='ground']")
    if ground is not None:
        world.remove(ground)


def remove_floor(source, output):
    """Copy a seed folder without the floor plane (for seeds made before make_seed did this)."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for f in sorted(source.glob('x_30-*.xml')):
        root = ET.parse(f).getroot()
        comp = root.find('compiler')
        comp.set('meshdir', os.path.relpath((source / comp.get('meshdir', '')).resolve(), output).replace(os.sep, '/'))
        drop_floor(root)
        ET.ElementTree(root).write(output / f.name)
    shutil.copy2(source / 'summary.json', output / 'summary.json')
    return output


def has_barre(assignment):
    return any(barre.is_barre(v) for v in assignment.values())


class PlaceHand(SlideHand):
    def __init__(self, m, p):
        super().__init__(m, p)
        self.shift_adr = int(m.joint('lh_shift').qposadr[0])
        self.lift_adr = int(m.joint('lh_lift').qposadr[0])
        self.place = {}
        self.parts_used = {}

    def with_place(self, offset, angles, dy, dz):
        rest = self.with_pose(offset, angles)
        rest[self.shift_adr], rest[self.lift_adr] = dy, dz
        return rest

    def try_pose(self, assignment, depth, offset, angles, dy, dz):
        self.rest = self.with_place(offset, angles, dy, dz)
        q, _, errors = Hand.press_pose(self, assignment, depth)
        miss = max(errors.values(), default=0.)
        problems, room = self.judge(assignment, q, True) if self.judge and miss <= REACHED_MM else (0, 0.)
        tight = room < WIRE_MARGIN_MM
        move = (abs(dy) + abs(dz) + abs(offset)) * 1000 + abs(angles[0]) + abs(angles[1])
        unreached = miss > REACHED_MM
        # Unreached poses are ranked by how far they miss (not by how little they move); reached ones by problems,
        # fret-wire room, then the least movement. The barre IK's warm starts are kept with the pose, so the final
        # plan reproduces the chosen one.
        score = (unreached, round(miss, 2) if unreached else 0., problems, tight, move, miss)
        warm = {k: v.copy() for k, v in getattr(self, '_barre_warm', {}).items()}
        return score, (offset, angles, dy, dz), warm

    def search(self, assignment, depth):
        """Best placements first (distinct ones only), from the coarse grid and the refinement around it."""
        coarse = sorted((self.try_pose(assignment, depth, 0., (0., 0.), dy, dz) for dy in COARSE for dz in COARSE),
                        key=lambda c: c[0])
        seen = list(coarse)
        best = coarse[0]
        for score, (_, _, dy0, dz0), _ in coarse[:KEEP]:
            for ddy, ddz, offset, angles in itertools.product(FINE, FINE, SLIDES, ANGLES):
                dy, dz = np.clip(dy0 + ddy, -LIMIT, LIMIT), np.clip(dz0 + ddz, -LIMIT, LIMIT)
                candidate = self.try_pose(assignment, depth, offset, angles, float(dy), float(dz))
                seen.append(candidate)
                if candidate[0] < best[0]:
                    best = candidate
                if not any(best[0][:4]):
                    break
            else:
                continue
            break
        top, keys = [], set()
        for c in sorted(seen, key=lambda c: c[0]):
            offset, angles, dy, dz = c[1]
            k = (round(offset, 4), tuple(round(float(a), 3) for a in angles), round(dy, 4), round(dz, 4))
            if k not in keys:
                keys.add(k)
                top.append(c)
            if len(top) == TOP:
                break
        return top

    def start_pose(self, key):
        """The pose the approach starts from: the neutral rest, with idle fingers already in their chosen shapes when
        idle_space.IDLE_FIRST is on (user, 2026-11-23: give the little finger an undisturbed position before the hand
        travels, as was done for the thumb; otherwise it sweeps across the strings on the way in)."""
        import idle_space
        rest = self.neutral.copy()
        if idle_space.IDLE_FIRST:
            for finger, shape in self.chosen.get(key, {}).items():
                self.set_shape(rest, finger, shape)
        return rest

    def press_pose(self, assignment, depth):
        key = frozenset(assignment.items())
        if not has_barre(assignment):
            self.place[key] = (0., 0.)
            q = super().press_pose(assignment, depth)
            return q
        if key not in CACHE:
            barres = [(f, v[0], v[1]) for f, v in assignment.items() if barre.is_barre(v)]
            specified = {b: barre.pressing_parts(b[0], (b[1], b[2])) for b in barres}
            other = {b: barre.TIP if tuple(p) == barre.TIP_MIDDLE else barre.TIP_MIDDLE for b, p in specified.items()}
            top, used = None, None
            for choice in (specified, other):
                barre.OVERRIDE.update(choice)
                found = self.search(assignment, depth)
                if top is None or found[0][0] < top[0][0]:
                    top, used = found, dict(choice)
                if not any(found[0][0][:4]):
                    break
            CACHE[key] = (used, top)
        used, top = CACHE[key]
        calls = CALLS[key] = CALLS.get(key, 0) + 1
        pick = min((calls - 1) // CYCLE, len(top) - 1) if CYCLE else 0
        best = top[pick]
        barre.OVERRIDE.update(used)
        self.parts_used[key] = {f'{f}:{"".join(s)}{n}': '+'.join(p) for (f, s, n), p in used.items()}
        offset, angles, dy, dz = best[1]
        self._barre_warm = best[2]
        self.slide[key], self.wrist[key], self.place[key] = offset, angles, (dy, dz)
        print(f'barre placement {pick + 1} of {len(top)}: {self.parts_used[key]} shift {dy * 1000:+.0f} mm, lift {dz * 1000:+.0f} mm, '
              f'slide {offset * 1000:+.0f} mm, wrist {tuple(round(float(a), 2) for a in angles)}, '
              f'score {tuple(round(float(x), 2) for x in best[0])}', flush=True)
        self.rest = self.with_place(offset, angles, dy, dz)
        q, pads, errors = super(SlideHand.__mro__[1], self).press_pose(assignment, depth)   # idle fingers make room
        self.rest = self.start_pose(key)
        return q, pads, errors

    def hover_pose(self, assignment, pads, base=None):
        key = frozenset(assignment.items())
        if key in self.place and self.place[key] != (0., 0.) and base is None:
            self.rest = self.with_place(self.slide[key], self.wrist[key], *self.place[key])
            try:
                return super(SlideHand.__mro__[1], self).hover_pose(assignment, pads, base)
            finally:
                self.rest = self.start_pose(key)
        return super().hover_pose(assignment, pads, base)


if __name__ == '__main__':
    if sys.argv[1] == '--no-floor':
        print('wrote', remove_floor(sys.argv[2], sys.argv[3]))
    else:
        print('wrote', make_seed(sys.argv[1], sys.argv[2]))
