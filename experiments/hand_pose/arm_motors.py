"""Stiffer wrist and forearm placement motors (user, 2026-11-29: "for viva la vida try stronger motors").

In songs the per-chord arm placement (wrist bend and tilt, forearm slide along and across the neck, toward the
fretboard) is the slowest part of a chord change: its motors are soft (wrist kp 8-10, slide kp 3000 with heavy
damping). Simply stiffening them in a calibrated scene breaks every hold (the soft arm sags under load and the holds
were calibrated with that sag; song_player.py --arm-gain), so the chords must be calibrated again with the stiffer
motors. make_seed() writes such a seed: stiffness and force limits x gain, damping x sqrt(gain).

    .venv/Scripts/python experiments/hand_pose/arm_motors.py <seed in> <seed out> <gain> [chord labels ...]
"""
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ARM = ('lh_A_slide', 'lh_A_shift', 'lh_A_lift')


def scale(value, k):
    return ' '.join(f'{float(x) * k:g}' for x in value.split())


def make_seed(source, output, gain, chords=None):
    source, output = Path(source), Path(output)
    shutil.copytree(source, output)
    for f in output.glob('x_30-*.xml'):
        tree = ET.parse(f)
        root = tree.getroot()
        for act in root.iter('position'):
            if act.get('name') in ARM:
                act.set('kp', scale(act.get('kp'), gain))
                act.set('kv', scale(act.get('kv'), gain ** .5))
                act.set('forcerange', scale(act.get('forcerange'), gain))
        for dflt in root.iter('default'):
            if dflt.get('class') in ('wrist_x', 'wrist_y'):
                pos = dflt.find('position')
                pos.set('kp', scale(pos.get('kp'), gain))
                pos.set('forcerange', scale(pos.get('forcerange'), gain))
                pos.set('kv', f'{.5 * (gain ** .5 - 1):g}')    # joint damping 0.5 + kv: total damping x sqrt(gain)
        compiler = root.find('compiler')
        if compiler is not None and compiler.get('meshdir') and not Path(compiler.get('meshdir')).is_absolute():
            compiler.set('meshdir', str((source / compiler.get('meshdir')).resolve()))
        tree.write(f)
    if chords:
        summary = json.loads((output / 'summary.json').read_text())
        entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
        entry['selected_chords'] = list(chords)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return output


if __name__ == '__main__':
    make_seed(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:] or None)
