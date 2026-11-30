"""Aim fingertips further from the fret wires, in memory.

install(mm): UkuleleParams.press_offset, for a finger alone on its fret.
install_fret_margin(mm): strum.planner.FRET_MARGIN, for fingers sharing a fret.
install_nut_margin(mm): a larger margin at the nut-side end only, for fingers sharing a fret.


The planner aims each pressing fingertip press_offset behind its fret wire
(3 mm in the project). In the human-like grip the real contact lands up to
about 2 mm from that, which left Dm, G7 and E7 only 0.5-0.9 mm from a wire.
install(mm) makes every profile('ek') built in this process use the given
offset: it wraps strum.ukulele.profile and replaces that name in every module
that imported it (calibration, transitions, the scene builder, the export and
this experiment's static check). Nothing on disk changes.
"""
import dataclasses
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / 'scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

MODULES = ('strum.ukulele', 'strum.fretting', 'strum.transitions', 'strum.export_chords',
           'build_geometry_scene', 'check_hand_pose')


def install_fret_margin(margin_mm):
    """Fingers sharing a fret are spread to its two ends, FRET_MARGIN from each wire (2 mm in the
    project). The planner reads the module-level constant at call time, so setting it here is enough."""
    import strum.planner as planner
    planner.FRET_MARGIN = margin_mm / 1000


def install_nut_margin(margin_mm):
    """Fingers sharing a fret: keep the nut-side end margin_mm from its lower wire (the bridge-side end
    stays FRET_MARGIN). In the human-like grip the finger aimed at the nut-side end rolls onto that wire
    as it settles (Dm: middle finger on the fret-1 wire; Fm: index on the nut; hand-pose log step 37).
    Recompiles Hand.press_pose in memory with that one line changed; a finger alone on its fret is
    unaffected. Subclasses look press_pose up at call time, so they pick it up."""
    import inspect
    import textwrap
    import strum.planner as planner
    planner.NUT_MARGIN = margin_mm / 1000
    hand = planner.Hand
    while hand.__module__ != 'strum.planner':            # planner.Hand may already point at an experiment hand
        hand = hand.__bases__[0]
    current = hand.__dict__['press_pose']
    wrapper = getattr(current, '_barre_wrapped', None)              # barre.with_context, if installed first
    original = hand.__dict__.get('_press_pose_original', wrapper or current)
    hand._press_pose_original = original
    source = textwrap.dedent(inspect.getsource(original))
    old = 'low, high = self.edges[fret - 1] + FRET_MARGIN, self.edges[fret] - FRET_MARGIN'
    if old not in source:
        raise RuntimeError('strum.planner.Hand.press_pose changed; update install_nut_margin')
    namespace = {}
    exec(compile(source.replace(old, old.replace('+ FRET_MARGIN', '+ NUT_MARGIN')), planner.__file__, 'exec'),
         planner.__dict__, namespace)
    hand.press_pose = namespace['press_pose']
    if wrapper is not None:
        import barre
        hand.press_pose = barre.with_context(hand.press_pose)


def install(offset_mm):
    import strum.ukulele as ukulele
    original = getattr(ukulele, '_profile_original', ukulele.profile)
    ukulele._profile_original = original

    def profile(name):
        return dataclasses.replace(original(name), press_offset=offset_mm / 1000)

    for name in MODULES:
        try:
            module = sys.modules.get(name) or importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(module, 'profile'):
            module.profile = profile
    return profile
