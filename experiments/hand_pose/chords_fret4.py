"""Open (non-barre) chords that use fret 4, in memory, for experiment runs.

Requested 2026-11-21 for the songs (Riptide's Fmaj7; Em in Can't Help Falling
in Love and Viva la Vida; E and C#m in Hey, Soul Sister). The ukulele model
already has 5 frets, so geometry, note detection and the planner need no change;
only the policy's goal input grows (MAX_FRET 3 -> 4 in strum/rl/chords.py), which
waits for the chord-list freeze. The fret-4 barre chords (Bm 4222, E 4442, B 4322)
are tested with the barre chords (barre.py).

Frets on G C E A, fingering [finger, string, fret] (FF index, MF middle,
RF ring, LF little), chart-style. Ring finger on fret 4 where charts allow either
ring or little finger: the little-finger chords were the weak ones so far (Fm, Eb).
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FRET4 = {
    'Em':    ((0, 4, 3, 2), [['FF', 'A', 2], ['MF', 'E', 3], ['RF', 'C', 4]]),
    'Fmaj7': ((2, 4, 1, 0), [['FF', 'E', 1], ['MF', 'G', 2], ['RF', 'C', 4]]),
    'E':     ((1, 4, 0, 2), [['FF', 'G', 1], ['MF', 'A', 2], ['RF', 'C', 4]]),
    'C#m':   ((1, 1, 0, 4), [['MF', 'G', 1], ['FF', 'C', 1], ['LF', 'A', 4]]),
}

# Retried fingerings for chords that failed (strict rule kept; user, 2026-11-21).
RETRY = {
    'Fm': [['FF', 'G', 1], ['MF', 'E', 1], ['RF', 'A', 3]],   # ring finger on A3 instead of the little finger
}
# Second retry (seed-27b): little finger on C4 for Fmaj7 and E, whose fingers bumped on the way in with the
# ring finger (user's suggestion); Fm back to the chart fingering (the ring-finger version was worse).
RETRY_B = {
    'Fmaj7': [['FF', 'E', 1], ['MF', 'G', 2], ['LF', 'C', 4]],
    'E':     [['FF', 'G', 1], ['MF', 'A', 2], ['LF', 'C', 4]],
    'Fm':    [['FF', 'G', 1], ['MF', 'E', 1], ['LF', 'A', 3]],
}


def install():
    """Add these to strum.ukulele.CHORDS (after chords_more.install(): all 23 earlier chords too)."""
    import chords_more
    from strum import ukulele
    chords_more.install()
    for name, (frets, _) in FRET4.items():
        ukulele.CHORDS[name] = frets


def make_seed(source, output):
    """Copy a seed (with slide, gravity, ...) and add the chords above; only the mount and marker are used."""
    source, output = Path(source), Path(output)
    shutil.copytree(source, output)
    summary = json.loads((output / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    for name, (frets, fingering) in FRET4.items():
        if name in entry['chords']:
            continue
        shutil.copy2(output / 'x_30-C.xml', output / f'x_30-{name}.xml')
        entry['selected_chords'].append(name)
        entry['chords'][name] = {'fingering': fingering}
    for name, fingering in RETRY.items():
        entry['chords'][name] = {'fingering': fingering}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return output


if __name__ == '__main__':
    print('wrote', make_seed(sys.argv[1], sys.argv[2]))
