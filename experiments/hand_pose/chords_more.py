"""Thirteen more open-position chords (frets 0-3, no barre), in memory, for experiment runs.

Chosen 2026-11-21 after the ten-chord work: the user's picks (Gm, Em7, Cmaj7,
D, Fm) plus every remaining distinct shape in the same category (D7 open form,
F#m, Amaj7, Csus4, Gsus2, Dsus2, Caug, Eb). Left out as duplicates of shapes
already present: G6 (= Em7), Asus4 (= Dsus2), Dsus4 (= Gsus2), C6 (= Am7).
Left out by category: Am7 (no pressed strings); fret 4 (Em, E, Fmaj7, Bm);
barre (Bb, Cm, Gmaj7, D7 barre form, B7); four fingers (F7, Dm7).

Frets on G C E A, fingering [finger, string, fret] (FF index, MF middle,
RF ring, LF little), chart-style.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MORE = {
    'Gm':    ((0, 2, 3, 1), [['FF', 'A', 1], ['MF', 'C', 2], ['RF', 'E', 3]]),
    'Em7':   ((0, 2, 0, 2), [['FF', 'C', 2], ['MF', 'A', 2]]),
    'Cmaj7': ((0, 0, 0, 2), [['MF', 'A', 2]]),
    'D':     ((2, 2, 2, 0), [['FF', 'G', 2], ['MF', 'C', 2], ['RF', 'E', 2]]),
    'Fm':    ((1, 0, 1, 3), [['FF', 'G', 1], ['MF', 'E', 1], ['LF', 'A', 3]]),
    'D7':    ((2, 0, 2, 0), [['FF', 'G', 2], ['MF', 'E', 2]]),
    'F#m':   ((2, 1, 2, 0), [['MF', 'G', 2], ['FF', 'C', 1], ['RF', 'E', 2]]),
    'Amaj7': ((1, 1, 0, 0), [['MF', 'G', 1], ['FF', 'C', 1]]),
    'Csus4': ((0, 0, 1, 3), [['FF', 'E', 1], ['RF', 'A', 3]]),
    'Gsus2': ((0, 2, 3, 0), [['FF', 'C', 2], ['RF', 'E', 3]]),
    'Dsus2': ((2, 2, 0, 0), [['MF', 'G', 2], ['RF', 'C', 2]]),
    'Caug':  ((1, 0, 0, 3), [['FF', 'G', 1], ['RF', 'A', 3]]),
    'Eb':    ((0, 3, 3, 1), [['FF', 'A', 1], ['RF', 'C', 3], ['LF', 'E', 3]]),
}


def install():
    """Add these to strum.ukulele.CHORDS (after chords10.install(), which also fixes the G7 label bug)."""
    import chords10
    from strum import ukulele
    chords10.install()
    for name, (frets, _) in MORE.items():
        ukulele.CHORDS[name] = frets


def make_seed(source, output):
    """Copy a seed (with slide, gravity, ...) and add the chords above; only the mount and marker are used."""
    source, output = Path(source), Path(output)
    shutil.copytree(source, output)
    summary = json.loads((output / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    for name, (frets, fingering) in MORE.items():
        if name in entry['chords']:
            continue
        shutil.copy2(output / 'x_30-C.xml', output / f'x_30-{name}.xml')
        entry['selected_chords'].append(name)
        entry['chords'][name] = {'fingering': fingering}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return output


if __name__ == '__main__':
    print('wrote', make_seed(sys.argv[1], sys.argv[2]))
