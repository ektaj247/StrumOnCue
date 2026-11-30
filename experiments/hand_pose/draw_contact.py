"""Close-ups of contacts inside the hand (a finger touching the palm or another finger), with the contact marked.

For each chord, loads calibration's saved scene and keyframe, holds the command
for 1 s (as the hold check does), finds every contact between two hand parts
that calibration counts as unwanted, and draws it from three sides with a red
sphere on the contact point. The ukulele is drawn faint so the hand shows.
Writes PNGs and a contacts.md page.

    .venv/Scripts/python experiments/hand_pose/draw_contact.py outputs/holds-human-23-nut6 Fm Eb
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import chords_more  # noqa: E402  (puts the repo root on sys.path)
from render_poses import write_png  # noqa: E402
from strum.fretting import compile_root  # noqa: E402

VIEWS = {f'view {i + 1}': dict(azimuth=a, elevation=-25.) for i, a in enumerate((0., 90., 180., 270.))}
TOUCHING = (np.array([1., .55, .1, 1.]), np.array([.1, .8, 1., 1.]))   # the two touching shapes: orange, blue


def hand_contacts(m, d):
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        n1, n2 = (m.body(int(m.geom_bodyid[g])).name for g in (c.geom1, c.geom2))
        if n1.startswith('lh_') and n2.startswith('lh_') and c.dist < 0:
            out.append((m.geom(int(c.geom1)).name, m.geom(int(c.geom2)).name, c.pos.copy(), -c.dist * 1000))
    return out


def main():
    run, chords = Path(sys.argv[1]), sys.argv[2:]
    chords_more.install()
    out = Path('outputs/hand-pose/contact-pictures') / run.name
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run / 'summary.json').read_text())
    page = [f'# Contacts inside the hand, {run.name}', '',
            'Orange and blue: the two touching collision shapes (first and second named). Red sphere: the contact point. '
            'Rest of the hand and the ukulele drawn faint. Pose: the saved keyframe after a 1 s hold.', '']
    for chord in chords:
        scene = run / chord / 'scene.xml'
        root = ET.parse(scene).getroot()
        m = compile_root(root, scene)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        ctrl = d.ctrl.copy()
        for _ in range(int(1. / m.opt.timestep)):
            d.ctrl[:] = ctrl
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        uke = m.body('ukulele').id
        contacts = hand_contacts(m, d)
        touching = {name for a, b, _, _ in contacts for name in (a, b)}
        for g in range(m.ngeom):
            body = m.body(int(m.geom_bodyid[g])).name
            if m.geom(g).name in touching:
                pair = next((a, b) for a, b, _, _ in contacts if m.geom(g).name in (a, b))
                m.geom_rgba[g] = TOUCHING[pair.index(m.geom(g).name)]
            elif int(m.geom_bodyid[g]) == uke:
                m.geom_rgba[g, 3] = min(m.geom_rgba[g, 3], .15)
            elif body.startswith('lh_'):
                m.geom_rgba[g, 3] = .25 if m.geom_contype[g] == 0 else 0.   # visual hand faint, other collision shapes hidden
        page += [f'## {chord}', '']
        if not contacts:
            page += ['No contact inside the hand after 1 s.', '']
            print(chord, 'no contact inside the hand', flush=True)
            continue
        deepest = max(contacts, key=lambda c: c[3])
        page += ['Contacts: ' + '; '.join(f'{a} + {b}, {depth:.2f} mm deep' for a, b, _, depth in contacts), '']
        m.vis.global_.offwidth, m.vis.global_.offheight = 800, 600
        renderer = mujoco.Renderer(m, 600, 800)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = deepest[2]
        cam.distance = .10
        option = mujoco.MjvOption()
        option.geomgroup[:] = 1                     # show collision shapes too
        for view, settings in VIEWS.items():
            cam.azimuth, cam.elevation = settings['azimuth'], settings['elevation']
            renderer.update_scene(d, cam, option)
            scn = renderer.scene
            for _, _, pos, _ in contacts:
                if scn.ngeom < scn.maxgeom:
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [.003, 0, 0], pos,
                                        np.eye(3).flatten(), np.array([1., .1, .1, 1.], dtype=np.float32))
                    scn.ngeom += 1
            name = f'{chord.replace("#", "sharp")}_{view.replace(" ", "-")}.png'
            write_png(out / name, renderer.render())
            page += [f'*{view}*', '', f'![{name}]({name})', '']
        renderer.close()
        print('drew', chord, len(contacts), 'contacts', flush=True)
    (out / 'contacts.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', out / 'contacts.md')


if __name__ == '__main__':
    main()
