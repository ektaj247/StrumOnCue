"""Idle fingers make room: a version of the planner's hand for the human-like grip.

The planner (strum/planner.py) moves only the pressing fingers and leaves every
other finger in one fixed rest pose. In the human-like grip that rest pose lays
the idle fingers over the fretboard right beside the pressing ones, so a
pressing finger that leans sideways runs into its neighbour.

IdleSpaceHand places the pressing fingers exactly like the planner, then, for
each chord, gives every idle finger the shape (sideways spread J4, knuckle J3,
outer joints J2 = J1) that keeps it clearest of the other fingers, the thumb and
the ukulele along the whole approach: rest -> hover -> press. Among shapes that
leave at least CLEAR_OK of room it picks the one closest to the normal rest pose.

Defined here only; strum/planner.py is not changed.
"""
import itertools
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strum.planner import FINGERS, Hand  # noqa: E402

# Candidate idle shapes (J4, J3, J2) in radians, clipped to the joint ranges.
SHAPES = list(itertools.product((-.3, 0., .3), (.6, 1.2, 1.5), (.3, .7, 1.3)))
# IDLE_WIDE (2026-11-23, for Gmaj7's little finger): idle fingers may also straighten or bend back at the knuckle
# (it reaches -15 deg), and each finger is kept clear of its own base bone in the palm (the little finger's
# metacarpal), which the obstacles above leave out. Off by default; earlier results are unchanged.
IDLE_WIDE = False
WIDE_SHAPES = list(itertools.product((-.3, 0., .3), (-.2, 0., .3), (0., .3)))
IDLE_FIRST = False     # idle fingers take their chosen shape before the hand travels (barre_place.PlaceHand.start_pose)
CUPS = (0., .4, .785)    # IDLE_WIDE: the little finger's cupping joint (LFJ5) is varied too; at 45 deg it clears Gmaj7
CLEAR_OK = .003      # 3 mm of room counts as enough
REACH = (.25, .5, .75, 1.)    # samples along rest -> hover
PRESS = (.5, 1.)              # samples along hover -> press
# Optional (install_thumb): the thumb also picks a clear shape per chord when its rest shape is not clear.
MOVE_THUMB = False
SPREAD = 0.          # rad; at hover, each pressing finger with a pressing neighbour turns (J4) away from it
THUMB_OK = .001     # the thumb keeps its rest shape unless that comes within 1 mm of a finger or the ukulele
THUMB_SHAPES = list(itertools.product((-.8, -.4, 0., .4, .8), (0., .4, .8, 1.2), (-.5, 0., .5)))   # THJ5, THJ4, THJ2


def install_thumb():
    global MOVE_THUMB
    MOVE_THUMB = True


def smooth(u):
    return u * u * (3 - 2 * u)


def path(rest, hover, press):
    """Joint states sampled along the approach, with the same easing calibration uses."""
    return ([rest + smooth(u) * (hover - rest) for u in REACH]
            + [hover + smooth(u) * (press - hover) for u in PRESS])


class IdleSpaceHand(Hand):
    def __init__(self, m, p):
        super().__init__(m, p)
        self.chosen = {}
        self.thumb = {}
        solid = lambda g: m.geom_contype[g] or m.geom_conaffinity[g]
        body_name = lambda g: m.body(int(m.geom_bodyid[g])).name
        self.finger_geoms = {f: [g for g in range(m.ngeom) if solid(g)
                                 and body_name(g).startswith(f'lh_{f.lower()}')
                                 and not body_name(g).startswith(f'lh_{f.lower()}metacarpal')]
                             for f in FINGERS}
        thumb = [g for g in range(m.ngeom) if solid(g) and body_name(g).startswith('lh_th')]
        uke = m.body('ukulele').id
        instrument = [g for g in range(m.ngeom) if solid(g) and int(m.geom_bodyid[g]) == uke]
        self.obstacles = {f: [g for o in FINGERS if o != f for g in self.finger_geoms[o]] + thumb + instrument
                          for f in FINGERS}
        if IDLE_WIDE:
            for f in FINGERS:
                self.obstacles[f] = self.obstacles[f] + [g for g in range(m.ngeom) if solid(g)
                                                         and (body_name(g) == f'lh_{f.lower()}metacarpal'
                                                              or body_name(g) == 'lh_palm')]
        self.joint_ranges = {}
        for f in FINGERS:
            ids = [m.joint(f'lh_{f}{j}').id for j in ('J4', 'J3', 'J2')]
            self.joint_ranges[f] = (m.jnt_range[ids, 0], m.jnt_range[ids, 1])

    def set_shape(self, q, finger, shape):
        if len(shape) == 4:                        # IDLE_WIDE: little finger shape with its cupping joint (LFJ5)
            q[self.adr(finger, 'J5')] = shape[3]
            shape = shape[:3]
        low, high = self.joint_ranges[finger]
        j4, j3, j2 = np.clip(shape, low + 1e-6, high - 1e-6)
        q[self.adr(finger, 'J4')], q[self.adr(finger, 'J3')] = j4, j3
        q[self.adr(finger, 'J2')] = q[self.adr(finger, 'J1')] = j2

    def clearance(self, finger, states):
        """Smallest gap (m, capped at 10 mm) between `finger` and its obstacles over the states."""
        m, k = self.m, self.k
        worst = .01
        for q in states:
            k.qpos[:] = q
            mujoco.mj_kinematics(m, k)
            for g in self.finger_geoms[finger]:
                for o in self.obstacles[finger]:
                    bg, bo = int(m.geom_bodyid[g]), int(m.geom_bodyid[o])
                    if m.body_parentid[bg] == bo or m.body_parentid[bo] == bg:
                        continue        # physics never collides a body with its parent (knuckle and its base bone)
                    worst = min(worst, mujoco.mj_geomDistance(m, k, g, o, .01, None))
        return worst

    def choose(self, assignment, press, hover):
        idle = sorted((f for f in FINGERS if f not in assignment),
                      key=lambda f: min((abs(FINGERS.index(f) - FINGERS.index(a)) for a in assignment), default=0))
        press, hover = press.copy(), hover.copy()
        shapes = {}
        for finger in idle:
            rest_shape = np.array([self.rest[self.adr(finger, j)] for j in ('J4', 'J3', 'J2')])
            scored = []
            cups = CUPS if IDLE_WIDE and finger == 'LF' else (None,)
            for shape, cup in itertools.product(SHAPES + (WIDE_SHAPES if IDLE_WIDE else []), cups):
                p, h = press.copy(), hover.copy()
                self.set_shape(p, finger, shape)
                self.set_shape(h, finger, shape)
                change = 0.
                if cup is not None:
                    change = abs(cup - self.rest[self.adr('LF', 'J5')])
                    p[self.adr('LF', 'J5')] = h[self.adr('LF', 'J5')] = cup
                # IDLE_WIDE scores from hover on: at rest the little finger already touches its own base bone, so
                # scoring from rest gave every shape the same worst value (the same tie the thumb chooser had).
                states = [h] + [h + u * (p - h) for u in PRESS] if IDLE_WIDE else path(self.rest, h, p)
                room = self.clearance(finger, states)
                scored.append((min(room, CLEAR_OK), -np.abs(np.array(shape) - rest_shape).sum() - change, room,
                               shape, cup))
            best = max(scored, key=lambda s: (s[0], s[1]))
            shapes[finger] = tuple(best[3]) + ((best[4],) if best[4] is not None else ())
            self.set_shape(press, finger, shapes[finger])
            self.set_shape(hover, finger, shapes[finger])
        return shapes

    def choose_thumb(self, press, hover):
        """Thumb shape (THJ5, THJ4, THJ2) for this chord: its rest shape if that keeps THUMB_OK of room from
        the fingers and the ukulele along the approach, otherwise the clearest shape (up to CLEAR_OK), closest to
        rest among equally clear ones. Only its stillness and staying clear matter (user, 2026-11-21)."""
        rest_shape = np.array([self.rest[a] for a in self.thumb_adr])
        # Judged at hover and on the way down to the press: the start of the reach is the same for every
        # shape (the thumb has not moved yet), and the slide and wrist tilt bring the hand to the neck later.
        states = lambda shape: [self.with_thumb(hover + smooth(u) * (press - hover), shape) for u in (0.,) + PRESS]
        room = self.thumb_clearance(states(rest_shape))
        if room >= THUMB_OK:
            return None
        scored = [(min(self.thumb_clearance(states(s)), CLEAR_OK), -np.abs(np.array(s) - rest_shape).sum(), s)
                  for s in THUMB_SHAPES]
        best = max(scored, key=lambda s: (s[0], s[1]))
        return best[2] if best[0] > room else None

    def with_thumb(self, q, shape):
        q = q.copy()
        for a, v, (low, high) in zip(self.thumb_adr, shape, self.thumb_range):
            q[a] = np.clip(v, low + 1e-6, high - 1e-6)
        return q

    def thumb_clearance(self, states):
        m, k = self.m, self.k
        worst = .01
        for q in states:
            k.qpos[:] = q
            mujoco.mj_kinematics(m, k)
            for g in self.thumb_geoms:
                for o in self.thumb_obstacles:
                    worst = min(worst, mujoco.mj_geomDistance(m, k, g, o, .01, None))
        return worst

    def _thumb_setup(self):
        m = self.m
        solid = lambda g: m.geom_contype[g] or m.geom_conaffinity[g]
        body_name = lambda g: m.body(int(m.geom_bodyid[g])).name
        self.thumb_geoms = [g for g in range(m.ngeom) if solid(g) and body_name(g).startswith('lh_th')]
        uke = m.body('ukulele').id
        self.thumb_obstacles = ([g for f in FINGERS for g in self.finger_geoms[f]]
                                + [g for g in range(m.ngeom) if solid(g) and int(m.geom_bodyid[g]) == uke])
        joints = [m.joint(f'lh_TH{j}').id for j in ('J5', 'J4', 'J2')]
        self.thumb_adr = [int(m.jnt_qposadr[j]) for j in joints]
        self.thumb_range = [tuple(m.jnt_range[j]) for j in joints]

    def press_pose(self, assignment, depth):
        q, pads, errors = super().press_pose(assignment, depth)
        hover = super().hover_pose(assignment, pads)
        shapes = self.choose(assignment, q, hover)
        key = frozenset(assignment.items())
        self.chosen[key] = shapes
        for finger, shape in shapes.items():
            self.set_shape(q, finger, shape)
        if MOVE_THUMB:
            if not hasattr(self, 'thumb_geoms'):
                self._thumb_setup()
            for finger, shape in shapes.items():
                self.set_shape(hover, finger, shape)
            thumb = self.choose_thumb(q, hover)
            self.thumb[key] = thumb
            if thumb is not None:
                q = self.with_thumb(q, thumb)
        return q, pads, errors

    def spread(self, assignment, q):
        """Turn each pressing finger with a pressing neighbour away from it (J4 +-SPREAD, whichever side gives its
        fingertip more room from the neighbours' fingertips)."""
        m, k = self.m, self.k
        pressing = [f for f in FINGERS if f in assignment]
        out = q.copy()
        for f in pressing:
            near = [o for o in pressing if abs(FINGERS.index(o) - FINGERS.index(f)) == 1]
            if not near:
                continue
            a = self.adr(f, 'J4')
            low, high = self.joint_ranges[f][0][0], self.joint_ranges[f][1][0]
            best = None
            for sign in (1., -1.):
                trial = q.copy()
                trial[a] = np.clip(q[a] + sign * SPREAD, low, high)
                k.qpos[:] = trial
                mujoco.mj_kinematics(m, k)
                tip = k.xpos[m.body(f'lh_{f.lower()}distal').id]
                room = min(np.linalg.norm(tip - k.xpos[m.body(f'lh_{o.lower()}distal').id]) for o in near)
                if best is None or room > best[0]:
                    best = (room, trial[a])
            out[a] = best[1]
        return out

    def hover_pose(self, assignment, pads, base=None):
        q = super().hover_pose(assignment, pads, base)
        if SPREAD:
            q = self.spread(assignment, q)
        key = frozenset(assignment.items())
        for finger, shape in self.chosen.get(key, {}).items():
            self.set_shape(q, finger, shape)
        if MOVE_THUMB and self.thumb.get(key) is not None:
            q = self.with_thumb(q, self.thumb[key])
        return q
