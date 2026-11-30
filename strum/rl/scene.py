"""mjlab entities for the fretting task: left hand and ukulele, human-like setup.

The hand is taken from the frozen table's calibrated scene (outputs/holds-final;
which one is named in the chord table), so it is the exact model the chords
were calibrated with: forearm under the neck on three slide joints (slide,
shift, lift) with their position motors, J1 = J2 distal coupling, soft
fingertip pad A. Only the hand is kept from that scene; the ukulele collision
geometry comes from strum.ukulele and is checked against the table.
"""
import hashlib

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.actuator.actuator import TransmissionType
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from ..ukulele import STRING_NAMES, fret_positions, profile, string_y, string_z
from .chords import FINGERS, ROOT, load_table


def hand_spec(table):
    scene = ROOT / table['hand_scene']
    if hashlib.sha256(scene.read_bytes()).hexdigest() != table['hand_scene_sha256']:
        raise ValueError('Hand scene changed since the chord table was exported: ' + str(scene))
    spec = mujoco.MjSpec.from_file(str(scene))
    mesh_dir = (scene.parent / spec.meshdir).resolve()
    spec.meshdir = 'assets'
    spec.assets = {f'assets/{f.name}': f.read_bytes() for f in mesh_dir.iterdir() if f.is_file()}
    # Keep only the hand: the ukulele is its own entity, lights and keyframes belong to the env.
    # Keyframes first: deleted after a body, a keyframe drops out of spec.keys but still compiles (MuJoCo 3.8.1).
    for key in list(spec.keys):
        spec.delete(key)
    for body in list(spec.worldbody.bodies):
        if body.name != 'lh_forearm':
            spec.delete(body)
    for item in list(spec.worldbody.geoms) + list(spec.worldbody.sites) + list(spec.worldbody.lights) + list(spec.worldbody.cameras):
        spec.delete(item)
    for pair in list(spec.excludes):
        if 'world' in (pair.bodyname1, pair.bodyname2):
            spec.delete(pair)
    # mjlab places a fixed-base entity through its own base frame, so the mount
    # pose from the chord table replaces the forearm's pose in the XML.
    spec.body('lh_forearm').pos = [0, 0, 0]
    spec.body('lh_forearm').quat = [1, 0, 0, 0]
    for finger in FINGERS:
        f = finger.lower()
        # Contact sensors match the fingertip collision shape by this name.
        spec.geom(f'lh_{f}distal_geom_1').name = f'lh_{f}distal_collision'
        spec.body(f'lh_{f}distal').add_site(
            name=f'pad_{f}', pos=table['pad_offset'], size=[.002, .002, .002], rgba=[0, 1, .2, 1])
    return spec


def ukulele_spec(table):
    p = profile(table['profile'])
    if p.to_dict() != table['parameters']:
        raise ValueError('Geometry changed since the chord table was exported')
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='ukulele')
    body.add_geom(name='neck', type=mujoco.mjtGeom.mjGEOM_BOX,
                  pos=[p.neck_length / 2, 0, -p.neck_depth / 2],
                  size=[p.neck_length / 2, p.neck_width / 2, p.neck_depth / 2], rgba=[.36, .19, .09, 1])
    body.add_geom(name='body_proxy', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                  pos=[.29, 0, -.035], size=[.105, .075, .035], rgba=[.62, .34, .14, 1])
    for i, name in enumerate(STRING_NAMES):
        body.add_geom(name='string_' + name, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      fromto=[0, string_y(p, i, 0), string_z(p, 0),
                              p.scale_length, string_y(p, i, p.scale_length), string_z(p, p.scale_length)],
                      size=[p.string_radius, 0, 0], friction=[.7, .01, .001], rgba=[.88, .88, .77, 1])
    for n, x in enumerate([0.] + fret_positions(p.scale_length, p.n_frets)):
        body.add_geom(name=f'fret_visual_{n}', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      fromto=[x, -p.neck_width / 2, p.fret_radius, x, p.neck_width / 2, p.fret_radius],
                      size=[p.fret_radius, 0, 0], contype=0, conaffinity=0, rgba=[.65, .65, .65, 1])
    return spec


def hand_cfg(table=None):
    table = table or load_table()
    first = next(iter(table['chords'].values()))       # reset_to_chord sets the real start
    joints = dict(zip(table['joint_names'], first['qpos']))
    joint_targets = tuple(t for t in table['actuator_targets'] if not t.endswith('J0'))
    tendon_targets = tuple(t for t in table['actuator_targets'] if t.endswith('J0'))
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=tuple(table['mount']['pos']), rot=tuple(table['mount']['quat']),
                                            joint_pos=joints, joint_vel={'.*': 0.}),
        spec_fn=lambda: hand_spec(table),
        articulation=EntityArticulationInfoCfg(actuators=(
            XmlActuatorCfg(target_names_expr=joint_targets),
            XmlActuatorCfg(target_names_expr=tendon_targets, transmission_type=TransmissionType.TENDON))))


def ukulele_cfg(table=None):
    table = table or load_table()
    return EntityCfg(init_state=EntityCfg.InitialStateCfg(pos=tuple(table['ukulele_pos'])),
                     spec_fn=lambda: ukulele_spec(table))
