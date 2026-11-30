"""Run any `python -m strum.fretting` command with idle fingers making room.

Points the planner's `Hand` at IdleSpaceHand (idle_space.py), in memory, for
this run only, in both places it is looked up (strum.fretting for calibration,
strum.planner for chord changes). Nothing on disk changes.

    .venv/Scripts/python experiments/hand_pose/fretting_with_space.py coverage \
        --run outputs/holds-human-4 --output outputs/coverage-human-4
    .venv/Scripts/python experiments/hand_pose/fretting_with_space.py transition \
        --run outputs/holds-human-4 --cycles 10 --two-hands --output outputs/two-hand-human-4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from idle_space import IdleSpaceHand  # noqa: E402  (also puts the repo root on sys.path)
import strum.fretting as fretting  # noqa: E402
import strum.planner as planner  # noqa: E402

fretting.Hand = IdleSpaceHand
planner.Hand = IdleSpaceHand
print('Running with IdleSpaceHand (idle fingers make room); planner files unchanged.', flush=True)

args = sys.argv[1:]

# Optional: --ten-chords adds A, Dm, A7, C7, G7 and E7 (chords10.py), in memory.
if '--ten-chords' in args:
    args.remove('--ten-chords')
    import chords10
    chords10.install()
    print('Six more chords added in memory (chords10.py); ukulele.py and fretting.py unchanged.', flush=True)

# Optional: --more-chords adds the six chords above plus thirteen more (chords_more.py), in memory.
if '--more-chords' in args:
    args.remove('--more-chords')
    import chords_more
    chords_more.install()
    print('Nineteen more chords added in memory (chords10.py, chords_more.py).', flush=True)

# Optional: --fret4-chords adds all of the above plus Em, Fmaj7, E and C#m (chords_fret4.py), in memory.
if '--fret4-chords' in args:
    args.remove('--fret4-chords')
    import chords_fret4
    chords_fret4.install()
    print('Fret-4 chords added in memory (chords_fret4.py) on top of the 23.', flush=True)

# Optional: --last-chords adds all of the above plus Am7 and Dm7 (chords_last.py), in memory.
if '--last-chords' in args:
    args.remove('--last-chords')
    import chords_last
    chords_last.install()
    print('Am7 and Dm7 added in memory (chords_last.py) on top of the 27.', flush=True)

# Optional: --barre adds barre support and the barre chords (barre.py), in memory. Use after the chord flags.
if '--barre' in args:
    args.remove('--barre')
    import barre
    barre.install()
    print('Barre fingers supported and barre chords added in memory (barre.py); planner.py and fretting.py unchanged.',
          flush=True)

# Optional: --thumb lets the thumb pick a clear shape per chord when its rest shape is not clear (idle_space.py).
if '--thumb' in args:
    args.remove('--thumb')
    import idle_space
    idle_space.install_thumb()
    print('Thumb picks a clear shape per chord when needed (idle_space.py).', flush=True)

# Optional: --palm-exception lets a finger's base segment touch the palm (barre.py); prints what it exempted.
if '--palm-exception' in args:
    args.remove('--palm-exception')
    import atexit
    import barre
    barre.install_palm_exception()
    print("Palm exception on: a finger's base segment may touch the palm (barre.py).", flush=True)
    atexit.register(lambda: print('Exempted palm contacts (largest force, N):',
                                  {' + '.join(k): round(v, 4) for k, v in barre.EXEMPT.items()}, flush=True))

# Optional: --press-offset MM aims fingertips MM behind the fret wire instead of 3 (press_offset.py).
if '--press-offset' in args:
    i = args.index('--press-offset')
    offset = float(args[i + 1])
    del args[i:i + 2]
    import press_offset
    press_offset.install(offset)
    print(f'Fingertips aimed {offset} mm behind the fret wire (press_offset.py); ukulele.py unchanged.', flush=True)

# Optional: --fret-margin MM keeps fingers that share a fret MM from its wires instead of 2 (press_offset.py).
if '--fret-margin' in args:
    i = args.index('--fret-margin')
    margin = float(args[i + 1])
    del args[i:i + 2]
    import press_offset
    press_offset.install_fret_margin(margin)
    print(f'Fingers sharing a fret kept {margin} mm from its wires (press_offset.py); planner.py unchanged.',
          flush=True)

# Optional: --nut-margin MM keeps the nut-side finger of a shared fret MM from its lower wire (press_offset.py).
if '--nut-margin' in args:
    i = args.index('--nut-margin')
    nut = float(args[i + 1])
    del args[i:i + 2]
    import press_offset
    press_offset.install_nut_margin(nut)
    print(f'Fingers sharing a fret: nut-side end kept {nut} mm from its wire (press_offset.py); planner.py unchanged.',
          flush=True)

# Optional: --avoid-palm: when choosing slide and wrist tilt, a pressing finger touching the palm is a problem.
if '--avoid-palm' in args:
    args.remove('--avoid-palm')
    import check_hand_pose
    check_hand_pose.AVOID_PALM = True
    print('Choosing poses that keep pressing fingers off the palm (check_hand_pose.AVOID_PALM).', flush=True)

# Optional: --spread RAD spreads neighbouring pressing fingers at hover, before landing (idle_space.py).
if '--spread' in args:
    i = args.index('--spread')
    spread = float(args[i + 1])
    del args[i:i + 2]
    import idle_space
    idle_space.SPREAD = spread
    print(f'Pressing fingers spread {spread} rad from their neighbours at hover (idle_space.py).', flush=True)

# Optional: --slide uses SlideHand (forearm slide + wrist tilt per chord, forearm_slide.py), judged like
# the static check. Needs a seed made by forearm_slide.make_seed.
if '--slide' in args:
    args.remove('--slide')
    from check_hand_pose import judge_for
    from forearm_slide import SlideHand

    class JudgedSlideHand(SlideHand):
        def __init__(self, m, p):
            super().__init__(m, p)
            self.judge = judge_for(self)

    fretting.Hand = planner.Hand = JudgedSlideHand
    print('Forearm slide and wrist tilt per chord (forearm_slide.py); planner files unchanged.', flush=True)

# Optional: --place uses PlaceHand (barre chords get their own hand placement, barre_place.py). Needs a seed made
# by barre_place.make_seed. Chords without a barre are planned exactly as with --slide.
if '--place' in args:
    args.remove('--place')
    from barre_place import PlaceHand
    from check_hand_pose import judge_for

    class JudgedPlaceHand(PlaceHand):
        def __init__(self, m, p):
            super().__init__(m, p)
            self.judge = judge_for(self)

    fretting.Hand = planner.Hand = JudgedPlaceHand
    print('Barre chords get their own hand placement (barre_place.py); planner files unchanged.', flush=True)

# Optional: --barre-tries N (with --place): calibration tries the N best barre placements, each at every press depth
# (placement 1 at all depths, then placement 2, ...). The placement search itself runs once per chord.
if '--barre-tries' in args:          # not '--placements': calibration uses that name for its seed folder
    i = args.index('--barre-tries')
    n = int(args[i + 1])
    del args[i:i + 2]
    import barre_place
    barre_place.TOP = n
    barre_place.CYCLE = len(fretting.DEPTHS)
    fretting.DEPTHS = list(fretting.DEPTHS) * n
    print(f'Barre chords: the {n} best placements, each tried at every press depth (barre_place.py).', flush=True)

# Optional: --idle-wide: idle fingers may straighten and the little finger may cup (LFJ5), kept clear of their own
# base bone and the palm, scored from hover; and they take that shape before the hand travels (idle_space.py).
if '--idle-wide' in args:
    args.remove('--idle-wide')
    import idle_space
    idle_space.IDLE_WIDE = idle_space.IDLE_FIRST = True
    print('Idle fingers: wider shapes, little finger may cup, shaped before the hand travels (idle_space.py).', flush=True)

# Optional: --right-angle DEG mounts the strumming hand at a human-like angle (right_hand.py).
if '--right-angle' in args:
    i = args.index('--right-angle')
    angle = float(args[i + 1])
    del args[i:i + 2]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'archive/hand_pose'))   # archived 2026-11-29
    import right_hand
    right_hand.install(angle)
    print(f'Strumming hand mounted at {angle:.0f} deg (right_hand.py); bimanual.py unchanged.', flush=True)

# Optional: --swing TILT uses the swinging strumming hand (swing.py) with the given forearm tilt.
if '--swing' in args:
    i = args.index('--swing')
    tilt = float(args[i + 1])
    del args[i:i + 2]
    import swing
    swing.install(tilt)
    print(f'Swinging strumming hand, forearm tilt {tilt:.0f} deg (swing.py); bimanual.py and strumming.py unchanged.',
          flush=True)

# Optional: --upright turns the whole two-hand scene to a player's pose (upright.py). Applied after
# any strumming-hand option, so it wraps whichever right hand is installed.
if '--upright' in args:
    args.remove('--upright')
    import upright
    upright.install()
    print('Scene turned upright with gravity (upright.py); bimanual.py unchanged.', flush=True)

sys.argv = ['strum.fretting'] + args
fretting.main()
