"""mjlab entities for strumming RL: the swinging right hand and the ukulele (assets/strum_scene_v1.xml)."""
import json
import math

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from ..rl.chords import ROOT, load_table
from ..rl.scene import ukulele_spec

SCENE = ROOT / 'assets/strum_scene_v1.xml'
META = json.loads(SCENE.with_suffix('.json').read_text())
FINGERS = ('ff', 'mf', 'rf', 'lf')
FINGER_PARTS = tuple(f'strum_rh_{f}{p}_geom_1' for f in FINGERS for p in ('proximal', 'middle', 'distal'))


def strum_hand_spec():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    mesh_dir = (SCENE.parent / spec.meshdir).resolve()
    spec.meshdir = 'assets'
    spec.assets = {f'assets/{f.name}': f.read_bytes() for f in mesh_dir.iterdir() if f.is_file()}
    for key in list(spec.keys):                    # keyframes first (see strum.rl.scene)
        spec.delete(key)
    for body in list(spec.worldbody.bodies):
        if body.name != 'right_stage':
            spec.delete(body)
    for item in list(spec.worldbody.geoms) + list(spec.worldbody.sites) + list(spec.worldbody.lights) + list(spec.worldbody.cameras):
        spec.delete(item)
    for pair in list(spec.excludes):
        if 'world' in (pair.bodyname1, pair.bodyname2):
            spec.delete(pair)
    return spec


def _start_pose():
    """Joint positions and actuator targets of the scene's neutral keyframe, with the swing at the top (before the
    G string), where the scripted strummer starts."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    joints = {m.joint(j).name: float(d.qpos[m.jnt_qposadr[j]]) for j in range(m.njnt)}
    joints['right_swing'] = META['hinge_top']
    targets = {}
    for i in range(m.nu):
        kind = mujoco.mjtObj.mjOBJ_JOINT if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else mujoco.mjtObj.mjOBJ_TENDON
        targets[mujoco.mj_id2name(m, kind, int(m.actuator_trnid[i, 0]))] = float(d.ctrl[i])
    targets['right_swing'] = META['hinge_top']
    tip_z = float(d.site('right_strum_tip').xpos[2] - d.xpos[m.body('ukulele').id][2])
    return joints, targets, tip_z


# TIP_Z: strum point height above the ukulele origin at the stage's home (0.7 mm above the string tops; the same at
# every swing angle, and the stage height moves it 1:1).
START_JOINTS, START_TARGETS, TIP_Z = _start_pose()


def _swing_geometry():
    """The swing as the scripted strummer measures it (experiments/hand_pose/swing.py, SwingStrummer): hinge anchor
    and strum-point arm in the ukulele frame at the neutral pose, and the hinge angle there. swing_angle() inverts it."""
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    uke = m.body('ukulele').id
    rot, origin = d.xmat[uke].reshape(3, 3), d.xpos[uke]
    local = lambda p: rot.T @ (p - origin)
    hinge = m.joint('right_swing')
    anchor = local(d.xanchor[hinge.id])
    arm = local(d.site('right_strum_tip').xpos) - anchor
    return {'anchor_y': float(anchor[1]), 'radius': float(math.hypot(arm[0], arm[1])),
            'base': float(math.atan2(arm[1], arm[0])), 'q0': float(d.qpos[hinge.qposadr[0]])}


SWING = _swing_geometry()


def strum_hand_cfg():
    joint_targets = tuple(t for t in START_TARGETS if not t.endswith('J0'))
    tendon_targets = tuple(t for t in START_TARGETS if t.endswith('J0'))
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(joint_pos=START_JOINTS, joint_vel={'.*': 0.}),
        spec_fn=strum_hand_spec,
        articulation=EntityArticulationInfoCfg(actuators=(
            XmlActuatorCfg(target_names_expr=joint_targets),
            XmlActuatorCfg(target_names_expr=tendon_targets, transmission_type=TransmissionType.TENDON))))


def strum_ukulele_spec(table):
    """The RL ukulele, with the strings' collision bits of the strumming scene: only the strumming fingers
    (contype 8) touch them; the palm and forearm (contype 4) pass over, as in the experiment."""
    spec = ukulele_spec(table)
    for name in ('G', 'C', 'E', 'A'):
        geom = spec.geom('string_' + name)
        geom.contype, geom.conaffinity = 2, 9
    return spec


def strum_ukulele_cfg(table=None):
    table = table or load_table()
    return EntityCfg(init_state=EntityCfg.InitialStateCfg(pos=tuple(table['ukulele_pos'])),
                     spec_fn=lambda: strum_ukulele_spec(table))
