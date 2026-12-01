"""The sound rule on arrays (numpy or torch), for scoring thousands of simulated copies at once.

Same rule as experiments/hand_pose/sound_rule.py, the project's main score (user, 2026-11-23):
  - a string is stopped at the highest fret where the hand presses it with at least PRESS_N, summed over the contact
    points inside that fret (any part of the hand); no such press means the open string;
  - it is muted if any hand contact of at least TOUCH_N lies between that fret and the bridge (for an open string,
    anywhere past the nut); touches on the nut side of the stopping fret do not change the sound.
The chord sounds right when every string sounds its target fret (0 = open) and none is muted.

Ready time, the RL version of the song player's ready margin (no strum in the RL task): the moment from which the new
chord sounds right and stays right to the end of the period. A song gives a change a window (end of the last stroke
of one chord to the first stroke of the next); the change is on cue at that tempo when the ready time fits in it.
WINDOWS_S lists the demo songs' tightest windows (docs/benchmark-v2.md; hand-pose log, step 69).

Only array operations numpy and torch share are used, so tests/test_sound_rule.py checks it without torch.
"""
PRESS_N = .01      # N, the strict rule's force threshold
TOUCH_N = .001     # N, a touch that mutes

WINDOWS_S = {
    .114: 'Riptide at 160 BPM',
    .144: 'Viva la Vida at 138 BPM',
    .177: 'Fly Me to the Moon at 120 BPM',
    .221: 'Riptide at 102 BPM',
    .260: 'island strum at 90 BPM (about what an arm move needs)',
    .435: 'Stand By Me at 118 BPM',
}


def stopped(force, x, edges):
    """Stopping fret and mute per string.

    force, x: [..., strings, slots], each contact's normal force (N) and its distance from the nut along the string
    (m); unused slots must carry force 0. edges: [nut = 0, fret 1 wire, ..., last fret wire], same array type.
    Returns (fret [..., strings], float, 0 = open; muted [..., strings], bool).
    """
    cell = (x[..., None] > edges).sum(-1)          # 0 behind the nut, n inside fret n, len(edges) past the last fret
    stop = force.sum(-1) * 0.
    for n in range(1, len(edges)):                  # ascending, so the highest pressed fret wins
        pressed = ((force * (cell == n)).sum(-1) >= PRESS_N) * 1.
        stop = stop * (1. - pressed) + n * pressed
    muted = ((force >= TOUCH_N) & (cell > stop[..., None])).sum(-1) > 0
    return stop, muted


def sounds_right(force, x, edges, target):
    """True where every string sounds its target fret. target: [..., strings], 0 = open."""
    stop, muted = stopped(force, x, edges)
    return ((stop == target) & ~muted).all(-1)
