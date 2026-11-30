"""Let the wrist tilt per chord (the user's idea, from a photo of a G chord).

WristHand is IdleSpaceHand (idle fingers make room) plus a per-chord wrist pose.
For each chord it first tries the wrist straight, exactly as before; a chord
that already reaches all its notes keeps the straight wrist. Only a chord that
cannot reach them tries a grid of wrist bends (WRJ1) and side-tilts (WRJ2)
within the joint limits, and keeps the one where every pressing finger reaches
its note with the least tilt. The approach still starts from the straight-wrist
rest pose, so the wrist moves into its tilt on the way to the chord.

Defined here only; strum/planner.py is not changed.
"""
import itertools

import numpy as np

from idle_space import IdleSpaceHand
from strum.planner import Hand

# Grid of wrist angles in radians: WRJ1 range [-0.698, 0.489], WRJ2 range [-0.524, 0.175].
BENDS = np.linspace(-.6, .45, 15)
TILTS = np.linspace(-.5, .15, 14)
REACHED_MM = 1.0               # the same limit the static check passes


class WristHand(IdleSpaceHand):
    def __init__(self, m, p):
        super().__init__(m, p)
        self.wrist_adr = [int(m.joint(j).qposadr[0]) for j in ('lh_WRJ1', 'lh_WRJ2')]
        self.neutral = self.rest.copy()
        self.wrist = {}
        # Optional judge(assignment, q) -> number of problems at the press pose (wrong notes by real
        # contact, fingers overlapping). check_hand_pose.Checker sets it; without it only reach counts.
        self.judge = None

    def with_wrist(self, angles):
        rest = self.neutral.copy()
        rest[self.wrist_adr] = angles
        return rest

    def press_pose(self, assignment, depth):
        key = frozenset(assignment.items())
        best = None
        for angles in [(0., 0.)] + list(itertools.product(BENDS, TILTS)):
            self.rest = self.with_wrist(angles)
            q, _, errors = Hand.press_pose(self, assignment, depth)
            miss = max(errors.values(), default=0.)
            problems = self.judge(assignment, q) if self.judge and miss <= REACHED_MM else 0
            score = (miss > REACHED_MM, problems, miss, abs(angles[0]) + abs(angles[1]))
            if best is None or score < best[0]:
                best = (score, angles)
            if angles == (0., 0.) and miss <= REACHED_MM and problems == 0:
                break
        angles = best[1]
        self.wrist[key] = angles
        # Idle fingers make room around the chosen wrist pose (IdleSpaceHand), then back to a straight rest.
        self.rest = self.with_wrist(angles)
        q, pads, errors = super().press_pose(assignment, depth)
        self.rest = self.neutral.copy()
        return q, pads, errors

    def hover_pose(self, assignment, pads, base=None):
        angles = self.wrist.get(frozenset(assignment.items()))
        if angles is not None and base is None:
            self.rest = self.with_wrist(angles)
            try:
                return super().hover_pose(assignment, pads, base)
            finally:
                self.rest = self.neutral.copy()
        return super().hover_pose(assignment, pads, base)
