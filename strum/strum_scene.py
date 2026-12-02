"""Strumming scene for RL: the swinging right hand and the ukulele, no fretting hand (strings ring open).

    python -m strum.strum_scene            # writes assets/strum_scene_v1.xml

Built from the experiment's composed scene (experiments/hand_pose/swing.py on the frozen C scene), then:
  * the fretting hand and everything attached to it are removed;
  * finger-string contact, which the experiment adds as explicit contact pairs (strum_contact.py), is made a
    per-geom rule instead, so it survives mjlab's per-entity build: the twelve finger segments (contype 8) touch the
    strings (conaffinity 8), frictionless (condim 1), with the pairs' softness; priority makes the finger's contact
    parameters win. As in the composed scene, they also collide with the neck and body (conaffinity 1);
  * a keyframe holds the hand at its neutral pose with the fingers curled.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'outputs/holds-final'
OUT = ROOT / 'assets/strum_scene_v1.xml'
MESHDIR = ROOT / 'external/mjlab_hand/src/mjlab_hand/robot/shadow_hand/xmls/assets'
FINGER_PARTS = tuple(f'strum_rh_{f}{p}_geom_1' for f in ('ff', 'mf', 'rf', 'lf') for p in ('proximal', 'middle', 'distal'))
SOLREF, SOLIMP = '0.02 1', '0.9 0.95 0.001 0.5 2'      # strum_contact.py's pair softness


def _drop_left_hand(root):
    world = root.find('worldbody')
    world.remove(world.find("body[@name='lh_forearm']"))
    left = lambda v: v is not None and v.startswith('lh_')
    for section, keys in (('actuator', ('joint', 'tendon', 'name')), ('tendon', ('name',)),
                          ('equality', ('joint1', 'joint2', 'name')), ('contact', ('body1', 'body2')),
                          ('sensor', ('joint', 'site', 'name'))):
        parent = root.find(section)
        if parent is None:
            continue
        for child in list(parent):
            if any(left(child.get(k)) for k in keys):
                parent.remove(child)
    key = root.find('keyframe')
    if key is not None:
        root.remove(key)


def _finger_contact(root):
    for geom in root.iter('geom'):
        name = geom.get('name', '')
        if name in FINGER_PARTS:
            geom.attrib.update(contype='8', conaffinity='1', condim='1', priority='1', solref=SOLREF, solimp=SOLIMP)
        elif name.startswith('string_'):
            geom.set('conaffinity', str(int(geom.get('conaffinity', '1')) | 8))


def build(chord='C'):
    sys.path.insert(0, str(ROOT / 'experiments/hand_pose'))
    import swing                      # noqa: E402
    import strum.bimanual as bimanual
    swing.install(swing.TILT)
    m0, d0, root = bimanual.compose(FROZEN / chord / 'scene.xml', ROOT)
    right = {m0.joint(j).name: d0.qpos[m0.jnt_qposadr[j]] for j in range(m0.njnt)
             if m0.joint(j).name.startswith(('strum_', 'right_'))}
    _drop_left_hand(root)
    _finger_contact(root)
    from strum.fretting import compile_root
    m = compile_root(root, FROZEN / chord / 'scene.xml')
    d = mujoco.MjData(m)
    for name, value in right.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = value
    mujoco.mj_forward(m, d)
    ctrl = d.actuator_length.copy()
    key = ET.SubElement(root, 'keyframe')
    ET.SubElement(key, 'key', name='neutral', qpos=' '.join(f'{x:.9g}' for x in d.qpos),
                  ctrl=' '.join(f'{x:.9g}' for x in ctrl))
    root.find('compiler').set('meshdir', Path(__import__('os').path.relpath(MESHDIR, OUT.parent)).as_posix())
    return root


def geometry():
    """Strumming geometry the RL task needs, measured by the scripted contact strummer on the exported scene:
    hinge angles at the start and end of a stroke, the stage's home, the mute position, where each string lies
    across the stroke, and the scripted stroke timing."""
    import json
    import strum_contact as sc        # noqa: E402  (experiments/hand_pose, on sys.path after build())
    import strum_patterns as sp       # noqa: E402
    import swing                      # noqa: E402
    from strum.ukulele import string_y
    m = mujoco.MjModel.from_xml_path(str(OUT))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    p = swing.strumming_profile()
    st = sc.ContactStrummer(m, d, p, [0, 0, 0, 0], [(1., 'D'), (2., 'M')])
    meta = {'scene': OUT.relative_to(ROOT).as_posix(), 'x': st.x, 'y0': st.y0, 'y1': st.y1,
            'top': st.top, 'bottom': st.bottom,
            'string_y': [string_y(p, i, st.x) for i in range(4)],
            'shares': [(string_y(p, i, st.x) - st.y0) / (st.y1 - st.y0) for i in range(4)],
            'hinge_top': st.angle_for(st.top), 'hinge_bottom': st.angle_for(st.bottom),
            'stage_home': [float(v) for v in st.stage_home],
            'mute_y': st.mute_y, 'mute_drop': st.drop, 'stroke_depth': sc.DEPTH, 'soft_depth': sc.SOFT_DEPTH,
            'sweep_s': sp.SWEEP, 'mute_hold_s': sp.MUTE_HOLD, 'press_on_N': sc.ON_N, 'merge_s': sc.MERGE_S,
            'swing_kp': swing.SWING_KP, 'swing_kv': swing.SWING_KV}
    path = OUT.with_suffix('.json')
    path.write_text(json.dumps(meta, indent=1) + '\n')
    return path


def main():
    root = build()
    ET.indent(root)
    OUT.write_text(ET.tostring(root, encoding='unicode') + '\n', encoding='utf-8')
    m = mujoco.MjModel.from_xml_path(str(OUT))
    print(f'Saved {OUT.relative_to(ROOT)}: {m.nbody} bodies, {m.njnt} joints, {m.nu} actuators, {m.ngeom} geoms, '
          f'{m.npair} pairs')
    print('Saved', geometry().relative_to(ROOT))


if __name__ == '__main__':
    main()
