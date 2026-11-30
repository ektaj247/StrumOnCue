"""Close-up pictures of calibrated chords, as calibration left them (its saved scene and keyframe).

Each chord is drawn from the front (looking at the fretboard, turned so the G
string is on top) and down the neck from the headstock, zoomed on frets 0-3.
The target note for each finger is marked with a small green sphere and the
chord's fingering is written under the pictures. Writes PNGs and a chords.md
page (open with Ctrl+Shift+V in VS Code).

    .venv/Scripts/python experiments/hand_pose/draw_chords.py outputs/holds-human-23-gravity-b Dm D Fm Dsus2 Eb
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
from strum.ukulele import STRING_NAMES, fingertip_target, profile  # noqa: E402

FINGER = {'FF': 'index', 'MF': 'middle', 'RF': 'ring', 'LF': 'little'}
VIEWS = {'front': (dict(distance=.20, azimuth=90., elevation=-70.), 2),
         'end': (dict(distance=.20, azimuth=0., elevation=-3.), 1)}


def main():
    run = Path(sys.argv[1])
    chords = sys.argv[2:]
    chords_more.install()
    out = Path('outputs/hand-pose/chord-pictures') / run.name
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((run / 'summary.json').read_text())
    p = profile(summary['profile'])
    page = [f'# Chords from {run.name}', '',
            'Green spheres mark where each finger should press. Front: looking at the fretboard, '
            'G string on top, nut on the right. End: looking down the neck from the headstock, fretboard facing left.', '',
            'Contact markers: **blue** = a finger pressing its own note with an allowed segment; **red** = any other place '
            'the hand touches a string. The hand is drawn see-through so markers under the fingers show.', '']
    for chord in chords:
        record = summary['chords'][chord]
        scene = run / chord / 'scene.xml'
        root = ET.parse(scene).getroot()
        uke = root.find(".//body[@name='ukulele']")
        for i, (finger, string, fret) in enumerate(record['fingering']):
            x, y, z = fingertip_target(p, fret, STRING_NAMES.index(string))
            ET.SubElement(uke, 'site', name=f'show_target_{i}', pos=f'{x} {y} {z}', size='.0018',
                          rgba='.1 .9 .3 .9')
        for site in root.iter('site'):                     # a ring-finger reference marker, not a target
            if site.get('name') == 'ring_surface_reference':
                site.set('rgba', '0 0 0 0')
        m = compile_root(root, scene)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        m.vis.global_.offwidth, m.vis.global_.offheight = 800, 600
        import contact_marks
        contact_marks.see_through(m)
        renderer = mujoco.Renderer(m, 600, 800)
        cam = mujoco.MjvCamera()
        u = m.body('ukulele').id
        cam.lookat[:] = d.xpos[u] + d.xmat[u].reshape(3, 3) @ [.035, .0, .0]
        files = []
        import barre
        import contact_marks
        touching = contact_marks.marks(m, d, p, barre.group(record['fingering']), d.xpos[u].copy(),
                                       d.xmat[u].reshape(3, 3).copy())
        for view, (settings, turns) in VIEWS.items():
            cam.distance, cam.azimuth, cam.elevation = settings['distance'], settings['azimuth'], settings['elevation']
            renderer.update_scene(d, cam)
            contact_marks.draw(renderer.scene, touching)
            name = f'{chord.replace("#", "sharp")}_{view}.png'
            write_png(out / name, np.ascontiguousarray(np.rot90(renderer.render(), turns)))
            files.append(name)
        renderer.close()
        fingering = ', '.join(f'{FINGER[f]} on {s}{n}' for f, s, n in record['fingering'])
        trial = record['trials'][0]['screen']
        problem = ', '.join(' + '.join(pair) for pair in trial['unwanted_pairs'][:3]) or 'none'
        page += [f'## {chord}: {"accepted" if record["accepted"] else "not accepted"}', '',
                 f'Fingering: {fingering}. Press depth shown: {record["press_depth_m"] * 1000:+.2f} mm. '
                 f'First try: held {trial["hold_fraction"]:.0%}, unwanted contact {trial["unwanted_fraction"]:.0%} '
                 f'({problem}).', '',
                 'Contacts: ' + ('; '.join(f'{"OK" if (rgba == contact_marks.BLUE).all() else "WRONG"} {label}'
                                           for _, rgba, label in touching) or 'none') + '.', ''] + [
                     f'![{f}]({f})' for f in files] + ['']
        print('drew', chord, flush=True)
    (out / 'chords.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', out / 'chords.md')


if __name__ == '__main__':
    main()
