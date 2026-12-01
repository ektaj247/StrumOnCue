"""strum/sound_rule.py (array version used by RL evaluation) against the per-contact rule of
experiments/hand_pose/sound_rule.py. Needs numpy only.

    python -m unittest discover -s tests -t . -v
"""
import random
import unittest

import numpy as np

from strum.sound_rule import PRESS_N, TOUCH_N, sounds_right, stopped
from strum.ukulele import fret_positions

EDGES = [0.] + fret_positions(.381, 5)


def reference(items):
    """The per-string logic of experiments/hand_pose/sound_rule.sounding(), on (x, force) pairs: fret or None if muted."""
    def fret_of(x):
        for n in range(1, len(EDGES)):
            if EDGES[n - 1] < x < EDGES[n]:
                return n
        return None
    per_fret = {}
    for x, f in items:
        n = fret_of(x)
        if n:
            per_fret[n] = per_fret.get(n, 0.) + f
    stop = max([n for n, total in per_fret.items() if total >= PRESS_N], default=0)
    mute = any(f >= TOUCH_N and x > EDGES[stop] for x, f in items)
    return None if mute else stop


def arrays(strings, slots=8):
    force, x = np.zeros((4, slots)), np.zeros((4, slots))
    for s, items in enumerate(strings):
        for k, (pos, f) in enumerate(items):
            x[s, k], force[s, k] = pos, f
    return force, x


def mid(n):
    """A point inside fret n."""
    return (EDGES[n - 1] + EDGES[n]) / 2


class SoundRule(unittest.TestCase):
    def check(self, strings):
        force, x = arrays(strings)
        stop, muted = stopped(force, x, np.array(EDGES))
        for s, items in enumerate(strings):
            want = reference(items)
            got = None if muted[s] else int(stop[s])
            self.assertEqual(got, want, f'string {s}: {items}')

    def test_open_strings(self):
        self.check([[], [], [], []])

    def test_press_summed_over_points(self):
        # a soft pad splits one press into points under 0.01 N each (the barre Dsus2 bug)
        self.check([[(mid(2), .006), (mid(2) + .001, .006)], [], [], []])

    def test_highest_fret_wins_and_nut_side_touch_ignored(self):
        self.check([[(mid(1), .2), (mid(3), .1)], [(mid(1), .0005)], [], []])

    def test_touch_past_the_stop_mutes(self):
        self.check([[(mid(2), .2), (mid(4), .002)], [(mid(1), .002)], [], []])

    def test_touch_beyond_last_fret_mutes(self):
        self.check([[], [(EDGES[-1] + .03, .002)], [], []])

    def test_chord(self):
        # C: A string at fret 3, other strings open
        force, x = arrays([[], [], [], [(mid(3), .15)]])
        self.assertTrue(sounds_right(force, x, np.array(EDGES), np.array([0, 0, 0, 3])))
        self.assertFalse(sounds_right(force, x, np.array(EDGES), np.array([0, 0, 0, 2])))
        force[1, 0], x[1, 0] = .002, mid(2)       # a finger brushing the open C string
        self.assertFalse(sounds_right(force, x, np.array(EDGES), np.array([0, 0, 0, 3])))

    def test_random_against_reference(self):
        rng = random.Random(1)
        for _ in range(2000):
            strings = [[(rng.uniform(-.005, EDGES[-1] + .05), rng.choice([0., .0005, .002, .006, .02, .2]))
                        for _ in range(rng.randint(0, 6))] for _ in range(4)]
            self.check(strings)

    def test_batched_shapes(self):
        force, x = arrays([[(mid(2), .1)], [], [], []])
        force, x = np.stack([force, force * 0.]), np.stack([x, x])
        ok = sounds_right(force, x, np.array(EDGES), np.array([[2, 0, 0, 0], [2, 0, 0, 0]]))
        self.assertEqual(ok.tolist(), [True, False])


if __name__ == '__main__':
    unittest.main()
