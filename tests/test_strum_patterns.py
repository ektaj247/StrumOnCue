"""Strum patterns and the strumming split. Pure Python.

    python -m unittest discover -s tests -t . -v
"""
import unittest

from strum.strum_patterns import HELDOUT_PAIRS, PATTERNS, TRAIN_TEMPOS, combos, strokes


class Split(unittest.TestCase):
    def test_splits_disjoint(self):
        sets = [set(combos(s)) for s in ('train', 'dev', 'heldout-pair', 'heldout-tempo')]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                self.assertFalse(sets[i] & sets[j])

    def test_every_pattern_and_tempo_trained(self):
        train = combos('train')
        self.assertEqual({p for p, _ in train}, set(PATTERNS))
        self.assertEqual({b for _, b in train}, set(TRAIN_TEMPOS))

    def test_held_out_pairs_have_parts_in_training(self):
        train = combos('train')
        for p, b in HELDOUT_PAIRS:
            self.assertTrue(any(q == p for q, _ in train) and any(c == b for _, c in train))


class Strokes(unittest.TestCase):
    def test_slots(self):
        s = strokes('D.mD..m.', 120, 0., 2.)        # 0.25 s per slot, 8 slots per 2 s
        self.assertEqual([(t, k) for t, k, _ in s], [(0., 'D'), (.5, 'M'), (.75, 'D'), (1.5, 'M')])

    def test_soft_and_wrap(self):
        s = strokes('D.dudu', 60, 0., 6.)            # 0.5 s per slot, twelve slots
        self.assertEqual(len(s), 10)
        self.assertEqual([soft for _, _, soft in s[:5]], [False, True, True, True, True])


if __name__ == '__main__':
    unittest.main()
