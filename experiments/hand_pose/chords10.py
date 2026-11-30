"""Six more chords (roadmap milestone 8), added in memory for experiment runs.

Frets are from the roadmap; fingerings are the usual ones for each chord
(approved 2026-11-21). install() adds them to strum.ukulele.CHORDS (the same
dict every module imported) and fixes, in memory, calibration's chord naming:
strum/fretting.py names a chord 'G' when its seed label merely starts with
'G', which would turn G7 into G. Here only the label 'G3' means G.

make_seed() writes a seed folder with all ten chords from an existing
four-chord seed (the forearm mount and fingertip marker are copied).
"""
import inspect
import json
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Frets on G C E A, and fingering as [finger, string, fret].
NEW = {
    'A':  ((2, 1, 0, 0), [['MF', 'G', 2], ['FF', 'C', 1]]),
    'Dm': ((2, 2, 1, 0), [['MF', 'G', 2], ['RF', 'C', 2], ['FF', 'E', 1]]),
    'A7': ((0, 1, 0, 0), [['FF', 'C', 1]]),
    'C7': ((0, 0, 0, 1), [['FF', 'A', 1]]),
    'G7': ((0, 2, 1, 2), [['MF', 'C', 2], ['FF', 'E', 1], ['RF', 'A', 2]]),
    'E7': ((1, 2, 0, 2), [['FF', 'G', 1], ['MF', 'C', 2], ['RF', 'A', 2]]),
}


def chord_name(label):
    """Seed label -> chord name. Only the project's 'G3' label means G."""
    return 'G' if label == 'G3' else label


def install():
    from strum import ukulele
    import strum.fretting as fretting
    for name, (frets, _) in NEW.items():
        ukulele.CHORDS[name] = frets
    source = inspect.getsource(fretting.calibrate)
    old = "chord = 'G' if label.startswith('G') else label"
    if old in source:
        exec(compile(source.replace(old, "chord = 'G' if label == 'G3' else label"),
                     fretting.__file__, 'exec'), fretting.__dict__)


def make_seed(source, output):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for f in source.glob('x_30-*.xml'):
        root = ET.parse(f).getroot()
        comp = root.find('compiler')
        assets = (source / comp.get('meshdir', '')).resolve()
        comp.set('meshdir', os.path.relpath(assets, output))
        ET.ElementTree(root).write(output / f.name)
    summary = json.loads((source / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    for name, (_, fingering) in NEW.items():
        shutil.copy2(output / 'x_30-C.xml', output / f'x_30-{name}.xml')   # only the mount and marker are used
        entry['selected_chords'].append(name)
        entry['chords'][name] = {'fingering': fingering}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return output


if __name__ == '__main__':
    print('wrote', make_seed(sys.argv[1], sys.argv[2]))
