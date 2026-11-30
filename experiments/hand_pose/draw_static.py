"""Close-ups of chords as the static check plans them (no physics), for chords with no calibration yet.

Same two views as draw_chords.py (front, G string on top; end, down the neck),
with green spheres on the target notes, and the static check's verdict under
each picture. Uses the best pose, the slide hand, and the given flags.

    .venv/Scripts/python experiments/hand_pose/draw_static.py --barre --thumb \
        --seed outputs/hand-pose/seed-barre-slide-gravity --out outputs/hand-pose/chord-pictures/barre-static
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check_hand_pose as chp  # noqa: E402
from render_poses import write_png  # noqa: E402
from strum.ukulele import STRING_NAMES, fingertip_target  # noqa: E402

FINGER = {'FF': 'index', 'MF': 'middle', 'RF': 'ring', 'LF': 'little'}
VIEWS = {'front': (dict(distance=.20, azimuth=90., elevation=-70.), 2),
         'end': (dict(distance=.20, azimuth=0., elevation=-3.), 1)}


def contact_marks_legend():
    import contact_marks
    return contact_marks.LEGEND


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--seed', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--pose', type=Path, default=chp.ROOT / 'outputs/hand-pose/20261121-021900/best.json')
    a.add_argument('--barre', action='store_true')
    a.add_argument('--thumb', action='store_true')
    a.add_argument('--palm-exception', action='store_true')
    a.add_argument('--avoid-palm', action='store_true')
    a.add_argument('--spread', type=float)
    a.add_argument('--idle-wide', action='store_true', help='idle fingers may straighten; kept off their own base bone')
    a.add_argument('--knuckle-back', action='store_true', help='also try barre poses with the knuckle bent back')
    a.add_argument('--free-tip', type=float, default=0., help='fingertip joint planned on its own, may bend back RAD (test)')
    a.add_argument('--fret-margin', type=float, default=3.)
    a.add_argument('--nut-margin', type=float, default=6.)
    a.add_argument('chords', nargs='*', help='only these chords (default: all in the seed)')
    a = a.parse_args()
    import press_offset
    press_offset.install_fret_margin(a.fret_margin)
    press_offset.install_nut_margin(a.nut_margin)
    if a.barre or a.palm_exception:
        import barre
        barre.install()
        if a.palm_exception:
            barre.install_palm_exception()
    if a.idle_wide:
        import idle_space
        idle_space.IDLE_WIDE = True
        idle_space.IDLE_FIRST = True
    if a.knuckle_back:
        import barre
        barre.KNUCKLE_BACK = True
    if a.free_tip:
        import barre
        barre.FREE_TIP = a.free_tip
    if a.thumb:
        import idle_space
        idle_space.install_thumb()
    if a.avoid_palm:
        chp.AVOID_PALM = True
    if a.spread:
        import idle_space
        idle_space.SPREAD = a.spread
    chp.SEEDS = a.seed.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    checker = chp.Checker(chp.make_base_scene(a.out))
    best = json.loads(a.pose.read_text())
    pos, quat = checker.pose(np.array([best[n] for n in chp.NAMES]))
    result = checker.evaluate(pos, quat, ik='slide')
    m, d, p = checker.m, checker.d, checker.p
    m.vis.global_.offwidth, m.vis.global_.offheight = 800, 600
    import contact_marks
    contact_marks.see_through(m)
    renderer = mujoco.Renderer(m, 600, 800)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = checker.u_pos + checker.u_rot @ [.035, .0, .0]
    page = [f'# Static poses, {a.seed.name}', '',
            'Planned by the static check (no physics). Green spheres: target notes. Front: G string on top, nut on '
            'the right. End: down the neck from the headstock.', '', contact_marks_legend(), '']
    for chord, info in checker.chords.items():
        if a.chords and chord not in a.chords:
            continue
        r = result[chord]
        d.qpos[:] = r['q']
        mujoco.mj_forward(m, d)
        files = []
        import barre as _barre
        import contact_marks
        touching = contact_marks.marks(m, d, p, _barre.group(info['fingering']), checker.u_pos, checker.u_rot)
        for view, (settings, turns) in VIEWS.items():
            cam.distance, cam.azimuth, cam.elevation = settings['distance'], settings['azimuth'], settings['elevation']
            renderer.update_scene(d, cam)
            scn = renderer.scene
            for finger, string, fret in info['fingering']:
                x, y, z = fingertip_target(p, fret, STRING_NAMES.index(string))
                world = checker.u_pos + checker.u_rot @ np.array([x, y, z])
                if scn.ngeom < scn.maxgeom:
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [.0018, 0, 0], world,
                                        np.eye(3).flatten(), np.array([.1, .9, .3, .9], dtype=np.float32))
                    scn.ngeom += 1
            contact_marks.draw(scn, touching)
            name = f'{chord.replace("#", "sharp")}_{view}.png'
            write_png(a.out / name, np.ascontiguousarray(np.rot90(renderer.render(), turns)))
            files.append(name)
        ok = r['miss_mm'] < chp.MISS_OK_MM and r['pen_mm'] < chp.PEN_OK_MM and not r['wrong'] and not r['path']
        problems = ', '.join([r['part']] * bool(r['part']) + r['wrong'] + r['path']) or 'none'
        fingering = ', '.join(f'{FINGER[f]} on {s}{n}' for f, s, n in info['fingering'])
        page += [f'## {chord}: {"passes" if ok else "fails"} (static)', '',
                 f'Fingering: {fingering}. Reach miss {r["miss_mm"]:.2f} mm, deepest unwanted overlap {r["pen_mm"]:.1f} mm. '
                 f'Problems: {problems}.', '',
                 'Contacts: ' + ('; '.join(f'{"OK" if (rgba == contact_marks.BLUE).all() else "WRONG"} {label}'
                                           for _, rgba, label in touching) or 'none') + '.', ''] + [
                     f'![{f}]({f})' for f in files] + ['']
        print('drew', chord, flush=True)
    renderer.close()
    (a.out / 'chords.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', a.out / 'chords.md')


if __name__ == '__main__':
    main()
