"""Strum patterns, tempos and the split for strumming RL (benchmark v2, docs/benchmark-v2.md).

A pattern is a string of eighth-note slots: D/U firm down/up stroke, d/u soft, m mute, '.' nothing.
"""
PATTERNS = {
    'P1': 'D.D.D.D.',
    'P2': 'DUDUDUDU',
    'P3': 'D.DU.UDU',
    'P4': 'D.D..UDU',
    'P5': 'D.mD..m.',
    'P6': 'd.d.d.dd.d.dd.d.',
    'P7': 'D.dudu',
    'P8': 'D.......',
}
TRAIN_TEMPOS = (70, 90, 110, 120)
HELDOUT_TEMPOS = (102, 138)
# Held-out pattern x tempo pairs: each pattern and tempo still trained at other combinations.
HELDOUT_PAIRS = (('P6', 120), ('P2', 90), ('P4', 70), ('P7', 110))
DEV_PAIRS = (('P5', 110), ('P7', 90))
SPLITS = ('train', 'dev', 'heldout-pair', 'heldout-tempo')


def combos(split):
    """(pattern, bpm) pairs of a split."""
    trained = [(p, b) for p in PATTERNS for b in TRAIN_TEMPOS]
    if split == 'train':
        return [c for c in trained if c not in HELDOUT_PAIRS + DEV_PAIRS]
    if split == 'dev':
        return list(DEV_PAIRS)
    if split == 'heldout-pair':
        return list(HELDOUT_PAIRS)
    if split == 'heldout-tempo':
        return [(p, b) for p in PATTERNS for b in HELDOUT_TEMPOS]
    raise ValueError(split)


def strokes(pattern, bpm, start, until):
    """[(time_s, kind, soft)] for slots from `start` up to `until`; kind 'D', 'U' or 'M'."""
    slot = 60. / bpm / 2.
    out, k = [], 0
    while start + k * slot < until:
        ch = pattern[k % len(pattern)]
        if ch != '.':
            kind = 'M' if ch == 'm' else ch.upper()
            out.append((start + k * slot, kind, ch in 'du'))
        k += 1
    return out
