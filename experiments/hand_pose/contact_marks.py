"""Markers for where the hand touches each string, for chord pictures (user, 2026-11-23: "mark the point on the
finger touching the particular string").

    marks(m, d, p, assign, origin, rotation) -> [(world position, rgba, label)]

Blue: a pressing segment of the finger assigned to that string, on its own note (the contact rule's "note").
Red: any other contact between the hand and a string (wrong string, wrong fret, wrong segment, idle finger).
Uses the contacts MuJoCo computed for the current state (call mj_forward first).
"""
import re

import mujoco
import numpy as np

from barre import allowed
from strum.ukulele import fret_positions

BLUE = np.array([.16, .47, .84, 1.], dtype=np.float32)
RED = np.array([.90, .16, .16, 1.], dtype=np.float32)
LEGEND = ('Contact markers: **blue** = a finger pressing its own note with an allowed segment; '
          '**red** = any other place the hand touches a string. The hand is drawn see-through so markers under '
          'the fingers show; green dots are the target notes.')


def marks(m, d, p, assign, origin, rotation, touch=.0002):
    edges = [0.] + fret_positions(p.scale_length, p.n_frets)
    out = []
    for c in d.contact[:d.ncon]:
        if c.dist > touch:
            continue
        names = [m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name]
        bodies = [m.body(int(m.geom_bodyid[int(g)])).name for g in (c.geom1, c.geom2)]
        if not any(n.startswith('string_') for n in names) or not any(b.startswith('lh_') for b in bodies):
            continue
        string = next(n for n in names if n.startswith('string_'))
        body = next(b for b in bodies if b.startswith('lh_'))
        found = re.match(r'lh_(ff|mf|rf|lf)(proximal|middle|distal)$', body)
        verdict = None
        if found and found.group(1).upper() in assign:
            point = rotation.T @ (np.array(c.pos) - origin)
            verdict = allowed(p, edges, assign, found.group(1).upper(), found.group(2), string, point)
        good = isinstance(verdict, tuple)
        label = f'{body.removeprefix("lh_")} on {string.removeprefix("string_")}'
        out.append((np.array(c.pos), BLUE if good else RED, label))
    return out


def see_through(m, alpha=.3):
    """Make the hand semi-transparent and hide the scene's own red target markers, so contact markers under the
    fingers show and red means only an unwanted contact (pictures only; the model's physics is unchanged)."""
    for g in range(m.ngeom):
        if m.body(int(m.geom_bodyid[g])).name.startswith('lh_'):
            m.geom_rgba[g, 3] = min(m.geom_rgba[g, 3], alpha)
    for i in range(m.nsite):
        if m.site(i).name.startswith('target_'):
            m.site_rgba[i, 3] = 0.


def draw(scene, items, size=.0022):
    """Add the markers to a mjvScene (after update_scene)."""
    for pos, rgba, _ in items:
        if scene.ngeom >= scene.maxgeom:
            break
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [size, 0, 0], pos,
                            np.eye(3).flatten(), rgba)
        scene.geoms[scene.ngeom].emission = 1.        # glow, so it shows through the see-through hand
        scene.ngeom += 1
