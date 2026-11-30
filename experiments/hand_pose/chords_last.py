"""The last open (non-barre) chords for the list, in memory, for experiment runs.

Am7 (0 0 0 0): no pressed strings; the hand only has to stay clear of all four
strings. Asked for by the user after the open-position batch; adds chord changes
where every finger lifts.
Dm7 (2 2 1 3): needed by Fly Me to the Moon and Can't Help Falling in Love. The
chart fingering uses all four fingers (the only four-finger chord); a three-finger
form with the middle fingertip segment across G2 and C2 is in barre.py (Dm7barre).

Frets on G C E A, fingering [finger, string, fret] (FF index, MF middle, RF ring,
LF little).
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAST = {
    'Am7': ((0, 0, 0, 0), []),
    'Dm7': ((2, 2, 1, 3), [['FF', 'E', 1], ['MF', 'G', 2], ['RF', 'C', 2], ['LF', 'A', 3]]),
}


def install():
    """Add these to strum.ukulele.CHORDS (after chords_fret4.install(): all 27 earlier chords too)."""
    import chords_fret4
    from strum import ukulele
    chords_fret4.install()
    for name, (frets, _) in LAST.items():
        ukulele.CHORDS[name] = frets


def make_seed(source, output):
    """Copy a seed and add the chords above; only the mount and marker are used."""
    source, output = Path(source), Path(output)
    shutil.copytree(source, output)
    summary = json.loads((output / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    for name, (frets, fingering) in LAST.items():
        if name in entry['chords']:
            continue
        shutil.copy2(output / 'x_30-C.xml', output / f'x_30-{name}.xml')
        entry['selected_chords'].append(name)
        entry['chords'][name] = {'fingering': fingering}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return output


if __name__ == '__main__':
    print('wrote', make_seed(sys.argv[1], sys.argv[2]))
