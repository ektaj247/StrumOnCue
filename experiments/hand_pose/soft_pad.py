"""Soft fingertip pads (exploration, 2026-11-23; user's idea, supported by published work on compliant fingertips:
PLATO Hand arXiv 2602.05156, distributed compliance arXiv 2404.05262; see docs/research/published-work.md).

The Shadow Hand's fingertip collision shapes are hard plastic in the model ("plastic_collision": solref 0.005, a
0.1 mm transition), about four times stiffer than the strings and neck (solref 0.02). A human fingertip pad sinks
1-3 mm when fretting a string. MuJoCo gives each collision shape its own contact softness: solref (time constant,
damping) and solimp (how the contact firms up with depth: dmin, dmax, width). PADS lists candidate settings for
the fingertip segment; solmix makes the fingertip's settings, not the string's, decide the contact.

    apply(m, name)               set a pad on every fingertip segment of a compiled model (in memory)
    make_seed(source, out, name) copy a seed folder with the pad written into the XML (for calibration)
    python soft_pad.py           press test: replay saved accepted holds with each pad, report depth and force
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FINGERS = ('ff', 'mf', 'rf', 'lf')
PADS = {   # name: (solref, solimp)
    'hard (model)': ((.005, 1.), (.5, .99, .0001, .5, 2.)),
    'pad A': ((.01, 1.), (.3, .95, .002, .5, 2.)),
    'pad B': ((.02, 1.), (.2, .95, .003, .5, 2.)),
    'pad C': ((.03, 1.), (.1, .95, .004, .5, 2.)),
}
SOLMIX = 100.


def apply(m, name):
    solref, solimp = PADS[name]
    for f in FINGERS:
        g = m.geom(f'lh_{f}distal_geom_1').id
        m.geom_solref[g], m.geom_solimp[g], m.geom_solmix[g] = solref, solimp, SOLMIX


def make_seed(source, output, name):
    """Copy a seed folder; every fingertip collision geom gets the pad's solref, solimp and solmix."""
    import shutil
    source, output = Path(source), Path(output)
    shutil.copytree(source, output)
    solref, solimp = PADS[name]
    for f in output.glob('x_30-*.xml'):
        tree = ET.parse(f)
        for geom in tree.getroot().iter('geom'):
            if geom.get('name') in {f'lh_{x}distal_geom_1' for x in FINGERS}:
                geom.set('solref', ' '.join(map(str, solref)))
                geom.set('solimp', ' '.join(map(str, solimp)))
                geom.set('solmix', str(SOLMIX))
        compiler = tree.getroot().find('compiler')
        if compiler is not None and compiler.get('meshdir') and not Path(compiler.get('meshdir')).is_absolute():
            compiler.set('meshdir', str((source / compiler.get('meshdir')).resolve()))
        tree.write(f)
    return output


def press_test(runs, chords, seconds=2.):
    """For each pad: replay each saved accepted hold from its keyframe and measure the fingertips' target contacts."""
    import chords_last
    chords_last.install()
    import barre
    barre.install()
    import strum.fretting as fretting
    from strum.ukulele import profile
    rows = []
    for name in PADS:
        for run in runs:
            summary = json.loads((Path(run) / 'summary.json').read_text())
            p = profile(summary['profile'])
            for chord in chords:
                record = summary['chords'].get(chord)
                if not record or not record['accepted']:
                    continue
                m, d = fretting.load(Path(run) / chord / 'scene.xml')
                apply(m, name)
                ctrl = d.ctrl.copy()
                strings = {m.geom('string_' + s).id for _, s, _ in record['fingering']}
                tips = {m.geom(f'lh_{f.lower()}distal_geom_1').id for f, _, _ in record['fingering']}
                depth, forces, held = [], [], []
                for step in range(int(seconds / m.opt.timestep)):
                    d.ctrl[:] = ctrl
                    mujoco.mj_step(m, d)
                    if d.time < .5:
                        continue
                    f, bad, _ = fretting.contact_forces(m, d, p, record['fingering'])
                    forces.append(np.mean(list(f.values())))
                    held.append(all(v >= .01 for v in f.values()) and bad < .01)
                    dd = [-c.dist for c in d.contact[:d.ncon] if {c.geom1, c.geom2} & tips and {c.geom1, c.geom2} & strings]
                    depth.append(max(dd) if dd else 0.)
                rows.append((name, chord, np.mean(depth) * 1000, np.mean(forces), np.mean(held)))
                print(f'{name:13s} {chord:6s} fingertip sinks {rows[-1][2]:.2f} mm, mean string force {rows[-1][3]:.2f} N, '
                      f'held cleanly {rows[-1][4]:.0%}', flush=True)
    return rows


if __name__ == '__main__':
    press_test(['outputs/holds-human-open-all'], sys.argv[1:] or ['Am', 'C', 'G', 'Dm', 'F', 'C#m'])
