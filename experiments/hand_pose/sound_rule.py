"""Sound rule: score a calibrated chord by what each string would sound, not by every contact (user, 2026-11-23:
"use a rule based on the sound, and keep the strict rule as a second score"). Why: the strict rule is stricter than
reality on contacts that do not change the sound (finger on finger, palm, brushing on the way in) and is kept as the
second score and for RL; see docs/risks.md entry 6.

Per string, at each moment of the 60 s hold (replayed from the run's saved scene, the same hold verification uses):
  - the string is stopped at the highest fret where the hand presses it with at least PRESS_N (0.01 N, the strict
    rule's force threshold) inside that fret, summed over all contact points there (any part of the hand); no such
    press means the open string;
  - it is muted if anything of the hand touches it (at least TOUCH_N, 1 mN) between that fret and the bridge,
    for an open string anywhere between the nut and the bridge;
  - touches on the nut side of the stopping fret, finger-on-finger and palm contacts are ignored: they do not change
    the sound.
Besides pass/fail (the one success rule), three measures are reported (user, 2026-11-29: switch to this design):
  * contact cleanliness: fraction of the hold (and of the way in, from calibration's kept trial) with unwanted contact
    of 0.01 N or more (the strict rule's bookkeeping: anything other than allowed note contacts), and its peak force;
  * force margin: each target string's mean pressing force; the weakest divided by 1 N (REAL_PRESS_N), the low end of
    what a real nylon string needs;
  * ready margin (chord changes in songs): in song_player.py.
A chord passes when all four strings sound their target fret (unlisted strings: open) for at least 95% of the hold
after the first 0.5 s, the strict rule's hold fraction. Approach contacts are not judged: only the held chord is
strummed. Not modelled (same as the strict rule): force needed for a clean note (about 1-3 N on a real nylon
string), buzzing, string bending.

    .venv/Scripts/python experiments/hand_pose/sound_rule.py RUN [RUN ...] [--chords C Am] [--jobs 4] [--seconds 60]
writes RUN/sound.json and prints one line per chord.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from strum.ukulele import fret_positions, profile  # noqa: E402

STRINGS = ('G', 'C', 'E', 'A')
PRESS_N = .01
TOUCH_N = .001
SETTLE_S = .5
REQUIRED = .95
SAMPLE_S = .01
REAL_PRESS_N = 1.    # low end of the 1-3 N a real nylon string needs to reach the fret (force margin reference)


def fret_of(edges, x):
    for n in range(1, len(edges)):
        if edges[n - 1] < x < edges[n]:
            return n
    return None


def sounding(m, d, p, edges, uke, string_ids, hand):
    """{string: (fret or None if muted, stopping part, muting part)} for the current state (after mj_forward)."""
    touches = {s: [] for s in STRINGS}
    wrench = np.zeros(6)
    for k, c in enumerate(d.contact[:d.ncon]):
        g1, g2 = int(c.geom1), int(c.geom2)
        for mine, other in ((g1, g2), (g2, g1)):
            if mine in hand and other in string_ids:
                mujoco.mj_contactForce(m, d, k, wrench)
                point = d.xmat[uke].reshape(3, 3).T @ (c.pos - d.xpos[uke])
                touches[string_ids[other]].append((float(point[0]), max(0., float(wrench[0])), hand[mine]))
    out = {}
    for s, items in touches.items():
        # force summed per fret over all contact points (a soft pad spreads one press over several points), as the
        # strict rule sums a string's force
        per_fret = {}
        for x, f, part in items:
            n = fret_of(edges, x)
            if n:
                total, parts = per_fret.get(n, (0., {}))
                parts[part] = parts.get(part, 0.) + f
                per_fret[n] = (total + f, parts)
        pressed = [n for n, (total, _) in per_fret.items() if total >= PRESS_N]
        stop = max(pressed, default=0)
        by = max(per_fret[stop][1].items(), key=lambda kv: kv[1])[0] if stop else None
        mute = next((part for x, f, part in items if f >= TOUCH_N and x > edges[stop]), None)
        out[s] = (None if mute else stop, by, mute)
    return out


def score(scene, fingering, prof, seconds=60.):
    import strum.fretting as fretting
    p = profile(prof)
    m, d = fretting.load(scene)
    edges = [0.] + fret_positions(p.scale_length, p.n_frets)
    uke = m.body('ukulele').id
    string_ids = {m.geom('string_' + s).id: s for s in STRINGS}
    hand = {g: m.body(int(m.geom_bodyid[g])).name.removeprefix('lh_') for g in range(m.ngeom)
            if m.body(int(m.geom_bodyid[g])).name.startswith('lh_')}
    target = {s: 0 for s in STRINGS} | {s: n for _, s, n in fingering}
    controls = d.ctrl.copy()
    every = max(1, int(round(SAMPLE_S / m.opt.timestep)))
    samples, right, wrong = 0, {s: 0 for s in STRINGS}, {s: {} for s in STRINGS}
    from barre import contact_forces as strict_contacts      # the strict rule's contact bookkeeping
    unwanted_samples, unwanted_peak, pairs, press = 0, 0., {}, {s: [] for _, s, _ in fingering}
    allright = 0
    for step in range(int(np.ceil(seconds / m.opt.timestep))):
        d.ctrl[:] = controls
        mujoco.mj_step(m, d)
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            break
        if d.time < SETTLE_S or step % every:
            continue
        mujoco.mj_forward(m, d)
        now = sounding(m, d, p, edges, uke, string_ids, hand)
        samples += 1
        forces, unwanted, current = strict_contacts(m, d, p, fingering)
        unwanted_samples += unwanted >= PRESS_N
        unwanted_peak = max(unwanted_peak, unwanted)
        for pair in current:
            pairs[' + '.join(pair)] = pairs.get(' + '.join(pair), 0) + 1
        for string, value in forces.items():
            press[string].append(value)
        ok = True
        for s, (fret, by, mute) in now.items():
            if fret == target[s]:
                right[s] += 1
            else:
                ok = False
                why = f'muted by {mute}' if fret is None else (f'fret {fret} ({by})' if fret else 'open')
                wrong[s][why] = wrong[s].get(why, 0) + 1
        allright += ok
    fraction = allright / samples if samples else 0.
    weakest = min((float(np.mean(v)) for v in press.values() if v), default=None)
    return {'pass': fraction >= REQUIRED, 'sound_fraction': fraction, 'samples': samples, 'target_frets': target,
            'hold_unwanted_fraction': unwanted_samples / samples if samples else None,
            'hold_unwanted_peak_N': unwanted_peak,
            'hold_unwanted_pairs': dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:3]),
            'press_N': {s: float(np.mean(v)) for s, v in press.items() if v},
            'weakest_press_N': weakest, 'force_margin': None if weakest is None else weakest / REAL_PRESS_N,
            'string_fraction': {s: right[s] / samples if samples else 0. for s in STRINGS},
            'string_wrong': {s: {k: v / samples for k, v in sorted(w.items(), key=lambda kv: -kv[1])[:2]}
                             for s, w in wrong.items() if w}}


def approach_cleanliness(record):
    """Unwanted contact on the way in (reach and press phases) of the trial calibration kept."""
    trial = next((t for t in record['trials'] if t['press_depth_m'] == record['press_depth_m']), None)
    if trial is None:
        return None, []
    phases = [ph for ph in trial['approach']['phases'] if ph['phase'] in ('reach', 'press')]
    return (max((ph['unwanted_fraction'] for ph in phases), default=None),
            sorted({' + '.join(p) for ph in phases for p in ph['unwanted_pairs']}))


def job(args):
    run, chord, fingering, prof, seconds = args
    try:
        return run, chord, score(Path(run) / chord / 'scene.xml', fingering, prof, seconds)
    except Exception as error:  # report and carry on with the other chords
        return run, chord, {'pass': False, 'error': repr(error)}


def describe(result):
    if 'error' in result:
        return 'error: ' + result['error']
    bits = [f"{s} {v:.0%}" + (f" ({', '.join(result['string_wrong'][s])})" if s in result['string_wrong'] else '')
            for s, v in result['string_fraction'].items() if v < REQUIRED]
    return f"sounds right {result['sound_fraction']:.0%}" + ('; ' + '; '.join(bits) if bits else '')


def main():
    a = argparse.ArgumentParser()
    a.add_argument('runs', nargs='+', type=Path)
    a.add_argument('--chords', nargs='*')
    a.add_argument('--jobs', type=int, default=4)
    a.add_argument('--seconds', type=float, default=60.)
    a = a.parse_args()
    work, reports = [], {}
    for run in a.runs:
        summary = json.loads((run / 'summary.json').read_text())
        reports[str(run)] = {'rule': __doc__.split('\n\n')[1], 'press_N': PRESS_N, 'touch_N': TOUCH_N,
                             'required_fraction': REQUIRED, 'seconds': a.seconds, 'chords': {}}
        for chord, record in summary['chords'].items():
            if a.chords and chord not in a.chords:
                continue
            work.append((str(run), chord, record['fingering'], summary['profile'], a.seconds))
    with ProcessPoolExecutor(a.jobs) as pool:
        for run, chord, result in pool.map(job, work):
            record = json.loads((Path(run) / 'summary.json').read_text())['chords'][chord]
            strict = record['accepted']
            result['strict_pass'] = strict
            result['approach_unwanted_fraction'], result['approach_unwanted_pairs'] = approach_cleanliness(record)
            reports[run]['chords'][chord] = result
            print(f"{Path(run).name:32s} {chord:11s} sound {'PASS' if result['pass'] else 'fail'}  "
                  f"strict {'PASS' if strict else 'fail'}  {describe(result)}", flush=True)
    for run, report in reports.items():
        out = Path(run) / 'sound.json'
        old = json.loads(out.read_text())['chords'] if out.exists() else {}
        report['chords'] = old | report['chords']
        out.write_text(json.dumps(report, indent=2))
        print('Saved', out)


if __name__ == '__main__':
    main()
