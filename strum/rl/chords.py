"""Chord table shared by the RL scene, command, rewards and evaluation.

Since 2026-11-29 the table is the human-like setup's (assets/rl_chords_v2.json,
made by python -m strum.rl_table export from the frozen 28-chord table):
forearm under the neck, real gravity, soft fingertip pad A, 26 chords, frets
0 to 4. The old palm-down table (rl_chords_v1.json, 4 chords) is kept for
reading Run 1, not for training.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE = ROOT / 'assets/rl_chords_v2.json'

FINGERS = ('FF', 'MF', 'RF', 'LF')
# Policy action layout: splay, proximal and coupled-distal target per finger.
ACTION_JOINTS = tuple(f'lh_{f}{j}' for j in ('J4', 'J3') for f in FINGERS)
ACTION_TENDONS = tuple(f'lh_{f}J0' for f in FINGERS)
MAX_FRET = 4          # highest fret any RL chord uses; goal is one-hot over 0..4 per string
SPLITS = ('train', 'dev', 'heldout')
# Chords never seen in v3-chordout training (compositional level 2). Each of their finger-string-fret contacts
# appears in at least one training chord (the index finger on C2 in only one).
CHORD_OUT = ('Em7', 'Csus4', 'G', 'Dm')


def load_table(path=TABLE):
    table = json.loads(Path(path).read_text())
    if table['schema'] != 2 or tuple(table['fingers']) != FINGERS:
        raise ValueError('Unsupported chord table: ' + str(path))
    if max(max(c['frets']) for c in table['chords'].values()) > MAX_FRET:
        raise ValueError('A chord uses a fret above MAX_FRET')
    table['chord_names'] = list(table['chords'])
    return table


def pairs(table, split):
    """Directed (source, target) chord pairs for a split.

    train, dev, heldout: the 518 / 66 / 66 split. all: every change.
    train-chordout: training changes that do not involve CHORD_OUT.
    chordout: every change into or out of a CHORD_OUT chord (the level-2 test).
    """
    if split == 'all':
        return [p for name in SPLITS for p in table['transitions'][name]]
    if split == 'train-chordout':
        return [p for p in table['transitions']['train'] if not set(p) & set(CHORD_OUT)]
    if split == 'chordout':
        return [p for p in pairs(table, 'all') if set(p) & set(CHORD_OUT)]
    return table['transitions'][split]
