"""Barre chords: one finger pressing several strings at one fret, in memory.

A barre finger lies flat across the strings: its pad, middle and proximal
segments may all press. The fingering format stays [finger, string, fret]; a
finger listed on several strings (all at one fret) is a barre finger:

    [['FF', 'E', 1], ['FF', 'A', 1], ['MF', 'C', 2], ['RF', 'G', 3]]   # Bb

What changes, all in memory (strum/ is not edited):

- Planner IK (`install`): for a barre finger, the finger's palm-side line
  (proximal capsule, middle capsule, pad) must cross every one of its strings
  at the press depth, inside the fret. Three finger joints (J4, J3, J2 = J1)
  against one equation per string, so the forearm slide and wrist tilt
  (SlideHand) supply the rest. Fingers alone on a string are unchanged.
- Calibration's note detection (`contact_forces`): a barre finger's three
  segments count as pressing on its own strings inside its fret; they may touch
  the fretboard inside that fret; and they may touch a string that another
  finger presses at a higher fret (that higher press sets the note, as on a real
  ukulele). Any other contact is unwanted, as before. For chords without a barre
  the result is identical to strum.fretting.contact_forces.
- The static check (check_hand_pose.py) uses the same rules through `allowed()`.
"""
import inspect
import json
import shutil
import sys
import textwrap
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strum.ukulele import STRING_NAMES, classify_contact, fret_positions, string_y, string_z  # noqa: E402

SEGMENTS = ('proximal', 'middle', 'distal')
BARRE_HOVER = .020   # a barre finger hovers this high (not the planner's 10 mm) so it clears the strings on the way in
OPEN_CLEAR = .0015   # a barre finger stays this far above strings that must ring open (or that another finger frets lower)
PALM_DOWN_TOL = .25  # pressing segments face the strings with their palm side: 1 + cos(angle to straight down) <= .25 (~41 deg)

# Which segments of a barre finger press (user, 2026-11-21): the fingertip segment alone for two strings, the
# fingertip and middle segments for three or four. The rest of the finger stays off the strings (it arches over
# strings that must ring open).
TIP = ('distal',)
TIP_MIDDLE = ('distal', 'middle')
ALL = ('distal', 'middle', 'proximal')
# The fingertip segment must press this string (the barre's top string); the other strings may be pressed by any of
# the barre's segments. User, 2026-11-23, for Cm with a ring-finger barre: "use the top of the ring finger to press
# the topmost string" (the first plan laid the fingertip beyond the open G string and pressed with lower segments).
TIP_ON = {('RF', ('C', 'E', 'A'), 3): 'C'}

# Frets on G C E A, fingering [finger, string, fret], pressing segments per barre finger. Names ending in "barre"
# are barre forms of chords already in the list (same notes, different fingering).
BARRE = {
    # failed open chords with several notes on one fret, retried as barres (user, 2026-11-21)
    'Dbarre':     ((2, 2, 2, 0), [['FF', 'G', 2], ['FF', 'C', 2], ['FF', 'E', 2]], {'FF': TIP_MIDDLE}),
    'Dsus2barre': ((2, 2, 0, 0), [['FF', 'G', 2], ['FF', 'C', 2]], {'FF': TIP}),
    'Ebbarre':    ((0, 3, 3, 1), [['FF', 'A', 1], ['RF', 'C', 3], ['RF', 'E', 3]], {'RF': TIP}),
    'Dm7barre':   ((2, 2, 1, 3), [['MF', 'G', 2], ['MF', 'C', 2], ['FF', 'E', 1], ['RF', 'A', 3]], {'MF': TIP}),
    # barre chords chosen for the list (roadmap section 1)
    'Gmaj7':      ((0, 2, 2, 2), [['FF', 'C', 2], ['FF', 'E', 2], ['FF', 'A', 2]], {'FF': TIP_MIDDLE}),
    'Cm':         ((0, 3, 3, 3), [['FF', 'C', 3], ['FF', 'E', 3], ['FF', 'A', 3]], {'FF': TIP_MIDDLE}),
    'Bb':         ((3, 2, 1, 1), [['FF', 'E', 1], ['FF', 'A', 1], ['MF', 'C', 2], ['RF', 'G', 3]], {'FF': TIP}),
    'B7':         ((2, 3, 2, 2), [['FF', 'G', 2], ['FF', 'E', 2], ['FF', 'A', 2], ['MF', 'C', 3]], {'FF': TIP_MIDDLE}),
    'Gm7':        ((0, 2, 1, 1), [['FF', 'E', 1], ['FF', 'A', 1], ['MF', 'C', 2]], {'FF': TIP}),
    'Bbm':        ((3, 1, 1, 1), [['FF', 'C', 1], ['FF', 'E', 1], ['FF', 'A', 1], ['RF', 'G', 3]], {'FF': TIP_MIDDLE}),
    'Bm7':        ((2, 2, 2, 2), [['FF', 'G', 2], ['FF', 'C', 2], ['FF', 'E', 2], ['FF', 'A', 2]], {'FF': TIP_MIDDLE}),
    # fret 4
    'Bm':         ((4, 2, 2, 2), [['FF', 'C', 2], ['FF', 'E', 2], ['FF', 'A', 2], ['RF', 'G', 4]], {'FF': TIP_MIDDLE}),
    'B':          ((4, 3, 2, 2), [['FF', 'E', 2], ['FF', 'A', 2], ['MF', 'C', 3], ['RF', 'G', 4]], {'FF': TIP}),
    'Ebarre':     ((4, 4, 4, 2), [['FF', 'A', 2], ['RF', 'G', 4], ['RF', 'C', 4], ['RF', 'E', 4]], {'RF': TIP_MIDDLE}),
    # alternative fingerings from player advice (2026-11-23; sources in docs/research/chord-technique.md)
    'Cm_ring':    ((0, 3, 3, 3), [['RF', 'C', 3], ['RF', 'E', 3], ['RF', 'A', 3]], {'RF': ALL}),   # user: ring
    'Cm_3f':      ((0, 3, 3, 3), [['MF', 'C', 3], ['RF', 'E', 3], ['LF', 'A', 3]], {}),       # three fingertips
    'D_alt':      ((2, 2, 2, 0), [['MF', 'G', 2], ['FF', 'C', 2], ['RF', 'E', 2]], {}),       # "2, 1, 3" order
    'Gmaj7_3f':   ((0, 2, 2, 2), [['FF', 'C', 2], ['MF', 'E', 2], ['RF', 'A', 2]], {}),       # three fingertips
}


def group(fingering):
    """[finger, string, fret] rows -> {finger: (string, fret)}, with a tuple of strings for a barre finger."""
    rows = {}
    for finger, string, fret in fingering:
        strings, at = rows.get(finger, ((), fret))
        if at != fret:
            raise ValueError(f'{finger} is listed on two frets')
        rows[finger] = (strings + (string,), fret)
    return {f: (s if len(s) > 1 else s[0], n) for f, (s, n) in rows.items()}


def strings_of(value):
    return value if isinstance(value, tuple) else (value,)


def is_barre(value):
    return isinstance(value[0], tuple)


PARTS = {}           # (finger, strings, fret) -> pressing segments, from BARRE
for _name, (_frets, _fingering, _parts) in BARRE.items():
    for _finger, _value in group(_fingering).items():
        if is_barre(_value):
            _key = (_finger, _value[0], _value[1])
            if PARTS.setdefault(_key, _parts[_finger]) != _parts[_finger]:
                raise ValueError('Two barre chords give one barre different segments: ' + str(_key))


OVERRIDE = {}        # (finger, strings, fret) -> segments chosen by the placement search (fallback, barre_place.py)


def pressing_parts(finger, value):
    """Body-name suffixes of a pressing finger that may press its strings."""
    if not is_barre(value):
        return ('distal',)
    key = (finger, value[0], value[1])
    return OVERRIDE.get(key) or PARTS.get(key, TIP_MIDDLE)


def allowed(p, edges, assign, finger, part, name, point):
    """How a contact between a pressing finger's `part` and instrument geom `name` at `point` counts.

    Returns ('note', string) for a press on its own note, 'ok' for an allowed touch (fretboard inside
    its own fret; a barre finger on a string that another finger presses higher), or None (unwanted).
    """
    value = assign[finger]
    strings, fret = strings_of(value[0]), value[1]
    if part not in pressing_parts(finger, value):
        return None
    if name.startswith('string_'):
        string = name.removeprefix('string_')
        if TIP_ON.get((finger, strings, fret)) == string and part != 'distal':
            return None
        label = classify_contact(p, point)
        if string in strings and label == (string, fret):
            return ('note', string)
        if is_barre(value) and label == (string, fret) and any(
                string in strings_of(v[0]) and v[1] > fret for f, v in assign.items() if f != finger):
            return 'ok'
        return None
    if name == 'neck' and edges[fret - 1] < point[0] < edges[fret]:
        return 'ok'
    return None


# ---------------------------------------------------------------- planner IK

CONTEXT = {'assign': {}}     # the chord being planned, so a barre finger knows which strings must stay clear


def with_context(function):
    """Wrap Hand.press_pose / hover_pose so barre_ik can see the whole chord."""
    def wrapped(self, assignment, *args, **kwargs):
        CONTEXT['assign'] = assignment
        return function(self, assignment, *args, **kwargs)
    wrapped._barre_wrapped = function
    return wrapped


def must_clear(finger, strings, fret):
    """Strings this barre finger must not touch: not its own, and not pressed higher by another finger."""
    assign = CONTEXT['assign']
    higher = {s for f, v in assign.items() if f != finger for s in strings_of(v[0]) if v[1] > fret}
    return [s for s in STRING_NAMES if s not in strings and s not in higher]


def palmar_axes(hand):
    """Palm-side direction of each finger segment in its own body frame, found by flexing its joint."""
    if hasattr(hand, '_palmar'):
        return hand._palmar
    from strum.planner import FINGERS
    m, k, out = hand.m, mujoco.MjData(hand.m), {}
    following = {'proximal': 'middle', 'middle': 'distal'}
    for f in FINGERS:
        straight = hand.rest.copy()
        for j in ('J4', 'J3', 'J2', 'J1'):
            straight[hand.adr(f, j)] = 0.
        for segment, joint in (('proximal', 'J3'), ('middle', 'J2'), ('distal', 'J1')):
            body = m.body(f'lh_{f.lower()}{segment}').id

            def tip(data):
                if segment == 'distal':
                    return data.xpos[body] + data.xmat[body].reshape(3, 3) @ hand.pad
                return data.xpos[m.body(f'lh_{f.lower()}{following[segment]}').id].copy()

            k.qpos[:] = straight
            mujoco.mj_kinematics(m, k)
            rotation, origin, before = k.xmat[body].reshape(3, 3).copy(), k.xpos[body].copy(), tip(k).copy()
            bent = straight.copy()
            bent[hand.adr(f, joint)] += .2
            k.qpos[:] = bent
            mujoco.mj_kinematics(m, k)
            move = rotation.T @ (tip(k) - before)
            axis = rotation.T @ (before - origin)
            axis /= np.linalg.norm(axis)
            move -= (move @ axis) * axis
            out[(f, segment)] = move / np.linalg.norm(move)
    hand._palmar = out
    return out


def underside(hand, data, finger):
    """Palm-side line of a finger in the instrument frame, and each segment's palm-side direction.

    Line: proximal start, PIP, DIP, pad (4 x 3, metres); segment i runs from point i to point i + 1
    (0 proximal, 1 middle, 2 distal). Capsule axes are moved by their radius to the palm side.
    """
    m = hand.m
    palmar = palmar_axes(hand)
    normals, points = {}, []
    for segment in SEGMENTS:
        body = m.body(f'lh_{finger.lower()}{segment}').id
        normals[segment] = hand.rotation.T @ (data.xmat[body].reshape(3, 3) @ palmar[(finger, segment)])
    for segment in ('proximal', 'middle'):
        g = m.geom(f'lh_{finger.lower()}{segment}_geom_1').id
        radius, half = m.geom_size[g][0], m.geom_size[g][1]
        axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
        centre = data.geom_xpos[g]
        origin = data.xpos[m.body(f'lh_{finger.lower()}{segment}').id]
        ends = [centre - half * axis, centre + half * axis]
        ends.sort(key=lambda e: np.linalg.norm(e - origin))          # joint end first
        for end in ends:
            points.append(hand.rotation.T @ (end - hand.origin) + radius * normals[segment])
    pad = hand.pad_local(data, finger)
    return np.array([points[0], (points[1] + points[2]) / 2, points[3], pad]), normals


def crossing(line, y, parts=SEGMENTS):
    """Point where the line crosses y, on one of `parts`, searching from the pad end; None if it does not."""
    for i in (2, 1, 0):
        if SEGMENTS[i] not in parts:
            continue
        a, b = line[i], line[i + 1]
        if (a[1] - y) * (b[1] - y) <= 0 and a[1] != b[1]:
            return a + (y - a[1]) / (b[1] - a[1]) * (b - a)
    return None


# Plan against the real collision shapes (2026-11-23, hand-pose log step 54). The straight palm-side line used before
# runs, for the fingertip segment, from the end of the middle segment to the pad marker, but the fingertip's
# collision shape is a rounded mesh that bulges up to about 4.5 mm below that line: barre D was planned with the
# fingertip 5.3 mm inside G, so in physics it stopped on G with C and E in the air. With TRUE_SHAPE, each string's
# gap is the signed distance between the pressing segments' collision shapes and the string (mj_geomDistance, the
# same convex shapes physics collides), and open strings are cleared by the whole finger's shapes. False: the line.
TRUE_SHAPE = True

# Test of the user's hypothesis (2026-11-23): barre chords fail because the fingertip joint cannot bend backward.
# On this hand the fingertip joint always equals the middle joint, so bending both back together was tested first
# (seed-place-barre-backbend: no change). A human flattens a barre by bending only the fingertip joint back.
# FREE_TIP = r plans the fingertip joint on its own, from -r rad (backward) to its normal maximum. Static check only:
# the real hand cannot do this. 0 = off (the real hand).
FREE_TIP = 0.

# The knuckle (J3) can bend 15 degrees backward (-0.26 rad); every IK start above had it bent forward. KNUCKLE_BACK
# adds starts with the knuckle bent back (user's suggestion, 2026-11-23: use the backward range the hand does have).
KNUCKLE_BACK = False


def shape_gap(hand, data, finger, parts, string, limit=.05):
    """Signed distance (m) from the closest of `parts` of `finger` to `string`, and the closest point on the string
    (instrument frame); (limit, None) when farther than `limit`."""
    m = hand.m
    target = m.geom('string_' + string).id
    best, point, fromto = limit, None, np.zeros(6)
    for part in parts:
        geom = m.geom(f'lh_{finger.lower()}{part}_geom_1').id
        d = mujoco.mj_geomDistance(m, data, geom, target, limit, fromto)
        if d < best:
            best, point = d, hand.rotation.T @ (fromto[3:] - hand.origin)
    return best, point


def barre_ik(hand, q, finger, strings, fret, dz, x=None):
    """Lay `finger` across `strings` at `fret`: its pressing segments (pressing_parts) cross each string dz above
    the string top inside the fret, palm side down; the rest of the finger stays OPEN_CLEAR above strings that
    must ring open. Returns (q, point, miss_mm)."""
    from strum.planner import FRET_MARGIN
    m, k, p = hand.m, hand.k, hand.p
    low, high = hand.edges[fret - 1] + FRET_MARGIN, hand.edges[fret] - FRET_MARGIN
    middle = (hand.edges[fret - 1] + hand.edges[fret]) / 2
    parts = pressing_parts(finger, (strings, fret))
    clear = [STRING_NAMES.index(s) for s in must_clear(finger, strings, fret)]
    index = [STRING_NAMES.index(s) for s in strings]
    joints = [m.joint(f'lh_{finger}{s}').id for s in ('J4', 'J3', 'J2')]
    lower, upper = m.jnt_range[joints, 0].copy(), m.jnt_range[joints, 1].copy()
    distal = m.joint(f'lh_{finger}J1').id
    if FREE_TIP:                                   # fingertip joint planned on its own, may bend back FREE_TIP rad
        lower = np.append(lower, -FREE_TIP)
        upper = np.append(upper, m.jnt_range[distal, 1])
    else:
        lower[2], upper[2] = max(lower[2], m.jnt_range[distal, 0]), min(upper[2], m.jnt_range[distal, 1])
    address = [hand.adr(finger, s) for s in ('J4', 'J3', 'J2', 'J1')]

    def error(v):
        k.qpos[:] = q
        k.qpos[address[:3]] = v[:3]
        k.qpos[address[3]] = v[3] if FREE_TIP else v[2]
        mujoco.mj_kinematics(m, k)
        line, normals = underside(hand, k, finger)
        residual, miss, hits = [], [], []
        for i in index:
            if TRUE_SHAPE:
                tip = TIP_ON.get((finger, strings, fret)) == STRING_NAMES[i]
                d, point = shape_gap(hand, k, finger, ('distal',) if tip else parts, STRING_NAMES[i])
                if point is None:
                    residual += [50., 50.]
                    miss.append(50.)
                    continue
                hits.append(point)
                ez = (d - dz) * 1000
                if x is not None:
                    ex = (point[0] - x) * 1000
                    residual += [ez, ex]
                    miss.append(np.hypot(ez, ex))
                else:
                    outside = (max(0., low - point[0]) + max(0., point[0] - high)) * 1000
                    residual += [ez, outside + .05 * (point[0] - middle) * 1000]
                    miss.append(np.hypot(ez, outside))
                continue
            y = string_y(p, i, middle)
            point = crossing(line, y, parts)
            if point is None:
                ends = line[[SEGMENTS.index(s) for s in parts] + [SEGMENTS.index(s) + 1 for s in parts]]
                gap = min(abs(ends[:, 1] - y)) * 1000
                residual += [gap, gap]
                miss.append(gap)
                continue
            hits.append(point)
            ez = (point[2] - (string_z(p, point[0]) + p.string_radius + dz)) * 1000
            if x is not None:
                ex = (point[0] - x) * 1000
                residual += [ez, ex]
                miss.append(np.hypot(ez, ex))
            else:
                outside = (max(0., low - point[0]) + max(0., point[0] - high)) * 1000
                residual += [ez, outside + .05 * (point[0] - middle) * 1000]
                miss.append(np.hypot(ez, outside))
        for part in parts:                         # palm side toward the strings (instrument -z)
            tilt = max(0., 1. + normals[part][2] - PALM_DOWN_TOL) * 20.
            residual.append(tilt)
            miss.append(tilt)
        if dz <= 0:                                # pressing: stay above strings that must ring open
            for i in clear:                        # one term per string, every call (least_squares needs a fixed size)
                if TRUE_SHAPE:
                    d, _ = shape_gap(hand, k, finger, SEGMENTS, STRING_NAMES[i])
                    short = max(0., OPEN_CLEAR - d) * 1000
                    residual.append(short)
                    miss.append(short)
                    continue
                point = crossing(line, string_y(p, i, middle))
                short = 0.
                if point is not None and 0. < point[0] < hand.edges[-1]:
                    short = max(0., OPEN_CLEAR - (point[2] - string_z(p, point[0]) - p.string_radius)) * 1000
                residual.append(short)
                miss.append(short)
        return np.array(residual), max(miss), hits

    best = None
    warm = getattr(hand, '_barre_warm', {})
    key = (finger, strings, fret, dz > 0)
    starts = ([warm[key]] if key in warm else []) + [np.asarray(q)[address[:3]], [0., .7, .1], [0., 1.2, .6],
                                                     [.3, 1., .3], [-.3, 1., .3]]
    if KNUCKLE_BACK:                               # user, 2026-11-23: also start with the knuckle bent back
        starts += [[0., -.25, .0], [0., -.25, .4], [.2, -.15, .2], [-.2, -.15, .2]]
    if FREE_TIP:
        starts = [np.append(np.asarray(s)[:3], np.asarray(s)[2]) if len(s) == 3 else s for s in starts]
    for seed in starts:
        start = np.clip(seed, lower + 1e-6, upper - 1e-6)
        fit = least_squares(lambda v: error(v)[0], start, bounds=(lower, upper), max_nfev=150)
        miss = float(error(fit.x)[1])
        if best is None or miss < best[1] - 1e-9:
            best = (fit.x, miss)
        if miss < .2:
            break
    warm[key] = best[0].copy()
    hand._barre_warm = warm
    out = np.array(q, dtype=float)
    out[address[:3]] = best[0][:3]
    out[address[3]] = best[0][3] if FREE_TIP else best[0][2]
    hits = error(best[0])[2]
    point = np.mean(hits, axis=0) if hits else hand.pad_local(k, finger).copy()
    return out, point, best[1]


def install_planner():
    """Hand.ik handles a tuple of strings as a barre; subclasses reach it through super() at call time.
    press_pose and hover_pose are wrapped so the barre IK sees the whole chord (must_clear)."""
    import strum.planner as planner
    hand = planner.Hand
    while hand.__module__ != 'strum.planner':
        hand = hand.__bases__[0]
    original = hand.__dict__.get('_ik_original', hand.ik)
    hand._ik_original = original

    def ik(self, q, finger, string, fret, dz, x=None):
        if isinstance(string, tuple):
            if dz == planner.HOVER:
                dz = max(BARRE_HOVER, planner.HOVER)
            return barre_ik(self, q, finger, string, fret, dz, x)
        return original(self, q, finger, string, fret, dz, x)

    hand.ik = ik
    for name in ('press_pose', 'hover_pose'):
        function = hand.__dict__[name]
        if not hasattr(function, '_barre_wrapped'):
            setattr(hand, name, with_context(function))


# ---------------------------------------------------------------- palm exception (optional)

# Off by default. With install_palm_exception(), a finger's proximal (base) segment touching the palm is not
# counted as unwanted. Seen in Fm, Eb and four barre chords at 0.02-1 mm: the palm's collision box has a sharp
# front edge right under the finger bases, while the visible hand does not overlap (hand-pose log, step 43).
# Fingertips, finger-on-finger contact and anything touching the ukulele stay judged as before.
PALM_EXCEPTION = False
EXEMPT = {}          # (finger geom, palm geom) -> largest exempted force seen, N


def palm_exempt(name1, name2):
    if not PALM_EXCEPTION:
        return False
    for a, b in ((name1, name2), (name2, name1)):
        if a.startswith('lh_palm') and b.startswith('lh_') and b.endswith('proximal_geom_1') and not b.startswith('lh_th'):
            return True
    return False


def install_palm_exception():
    global PALM_EXCEPTION
    PALM_EXCEPTION = True
    install_calibration()


# ---------------------------------------------------------------- calibration

def contact_forces(m, d, p, fingering):
    """Barre-aware strum.fretting.contact_forces (identical result for chords without a barre)."""
    uke = m.body('ukulele').id
    edges = [0.] + fret_positions(p.scale_length, p.n_frets)
    assign = group(fingering)
    part_of = {}
    for finger, value in assign.items():
        for part in SEGMENTS:
            part_of[m.geom(f'lh_{finger.lower()}{part}_geom_1').id] = (finger, part)
    hand = {i for i in range(m.ngeom)
            if m.body(int(m.geom_bodyid[i])).name.startswith(('lh_', 'strum_rh_'))}
    forces = {s: 0. for _, s, _ in fingering}
    unwanted = 0.
    pairs = set()
    wrench = np.zeros(6)
    for k, c in enumerate(d.contact):
        g1, g2 = int(c.geom1), int(c.geom2)
        if g1 not in hand and g2 not in hand:
            continue
        mujoco.mj_contactForce(m, d, k, wrench)
        force = max(0., float(wrench[0]))
        point = d.xmat[uke].reshape(3, 3).T @ (c.pos - d.xpos[uke])
        verdict = None
        for mine, other in ((g1, g2), (g2, g1)):
            if mine in part_of and other not in hand:
                finger, part = part_of[mine]
                verdict = allowed(p, edges, assign, finger, part, m.geom(other).name, point)
                break
        names = (m.geom(g1).name, m.geom(g2).name)
        if isinstance(verdict, tuple):
            forces[verdict[1]] += force
        elif verdict == 'ok':
            continue
        elif palm_exempt(*names):
            key = tuple(sorted(names))
            EXEMPT[key] = max(EXEMPT.get(key, 0.), force)
            continue
        else:
            unwanted += force
            if force >= .01:
                pairs.add(tuple(sorted((m.geom(g1).name, m.geom(g2).name))))
    return forces, unwanted, pairs


def install_calibration():
    """Point strum.fretting at the barre-aware contact rule and grouping (approach builds the assignment)."""
    import strum.fretting as fretting
    fretting.contact_forces = contact_forces
    fretting.group = group
    source = textwrap.dedent(inspect.getsource(fretting.approach))
    old = 'assignment = {f: (s, n) for f, s, n in fingering}'
    if old not in source:
        raise RuntimeError('strum.fretting.approach changed; update barre.install_calibration')
    exec(compile(source.replace(old, 'assignment = group(fingering)'), fretting.__file__, 'exec'), fretting.__dict__)


def install():
    """Everything above plus the BARRE chords in strum.ukulele.CHORDS (call after the chord installs)."""
    from strum import ukulele
    install_planner()
    install_calibration()
    for name, (frets, _, _) in BARRE.items():
        ukulele.CHORDS[name] = frets


def make_seed(source, output, names=None):
    """Copy a seed (with slide, gravity, ...) and add barre chords; only the mount and marker are used."""
    source, output = Path(source), Path(output)
    shutil.copytree(source, output)
    summary = json.loads((output / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    for name, (frets, fingering, _) in BARRE.items():
        if (names and name not in names) or name in entry['chords']:
            continue
        shutil.copy2(output / 'x_30-C.xml', output / f'x_30-{name}.xml')
        entry['selected_chords'].append(name)
        entry['chords'][name] = {'fingering': fingering}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return output


if __name__ == '__main__':
    print('wrote', make_seed(sys.argv[1], sys.argv[2], sys.argv[3:] or None))
