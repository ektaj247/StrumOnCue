"""Song compiler and two-hand player (step 2 of the demo plan; user, 2026-11-28).

A song file (manifests/songs/<song>.json) gives the tempo, the strum pattern (eighth-note slots, as in
strum_patterns.py) and, per section, the chord at each slot of each pattern cycle ("C@1 Dsus2@8": C from slot 1,
Dsus2 from slot 8). compile_song() turns it into timed strokes and timed chord changes. play() runs both hands in one
physics simulation of the frozen setup (outputs/holds-final: human-like grip, soft pad A):

  * Fretting hand: the IK planner's chord change (lift the fingers that leave, travel at hover height, press; fingers
    that keep their note stay down), squeezed into the gap between the last stroke of one chord and the first stroke
    of the next (split 1 : 2 : 1 like the planner's 0.5 / 1 / 0.5 s). The fretting hand is configured exactly as for
    calibration (same options), and the planner checks that every chord's press command matches its calibrated one.
  * Strumming hand: PatternStrummer (strum_patterns.py), expecting at each stroke the notes of the chord held then.

Scores:
  * notes: every string of every stroke at the right pitch and time (F1, onset error), from both hands together;
  * ready margin, per chord change: time from the moment the new chord sounds right (sound rule) and stays right,
    to the moment the next stroke reaches its first string. Positive means the chord was ready on cue.

    .venv/Scripts/python experiments/hand_pose/song_player.py viva-la-vida [--cycles 4]
writes outputs/songs/<song>/summary.json, expected and detected notes.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import strum_patterns as sp  # noqa: E402
from strum.ukulele import STRING_NAMES, fret_positions, string_y  # noqa: E402

SONGS = ROOT / 'manifests/songs'
RUN = ROOT / 'outputs/holds-final'
SPLIT = (1., 2., 1.)          # lift : travel : press, as the planner's 0.5 / 1 / 0.5 s
GUARD = .005                  # s kept free before the next stroke
SETTLE = 0.                   # s the press command finishes before that, for the force to build
ARM_GAIN = 1.                 # stiffness multiplier for the wrist and forearm placement motors (2026-11-29)
FEEDFORWARD = .045            # s: fretting command += FEEDFORWARD x its rate of change (velocity feed-forward; 2026-11-28)
SLIDE_MOVE = .001             # m: a forearm slide, shift or lift over this counts as an arm move (benchmark v2)
WRIST_MOVE = .02              # rad: a wrist turn over this counts as an arm move


_HAND = None
_LOOKS = False


def install(spread=.15):
    """Configure the fretting hand exactly as for the frozen calibration (fretting_with_space.py flags
    --last-chords --barre --thumb --place --avoid-palm --fret-margin 3 --nut-margin 6, plus --spread for E)."""
    global _HAND
    if _HAND is not None:          # the in-memory installs can run only once per process
        return _HAND
    import barre
    import barre_place
    import check_hand_pose
    import chords_last
    import idle_space
    import press_offset
    import strum.fretting as fretting
    import strum.planner as planner
    fretting.Hand = planner.Hand = idle_space.IdleSpaceHand
    chords_last.install()
    barre.install()
    idle_space.install_thumb()
    press_offset.install_fret_margin(3.)
    press_offset.install_nut_margin(6.)
    check_hand_pose.AVOID_PALM = True
    idle_space.SPREAD = spread

    class JudgedPlaceHand(barre_place.PlaceHand):
        def __init__(self, m, p):
            super().__init__(m, p)
            self.judge = check_hand_pose.judge_for(self)

    fretting.Hand = planner.Hand = _HAND = JudgedPlaceHand
    return JudgedPlaceHand


def compile_song(name, cycles=None, start=sp.START, bpm=None):
    """-> spec, strokes [(t, 'D'|'U'|'M')], chords [(t, chord)] (consecutive repeats merged), slot length."""
    spec = json.loads((SONGS / f'{name}.json').read_text())
    if bpm:
        spec['bpm'] = bpm
    pattern, slot = spec['pattern'], 60 / spec['bpm'] / 2
    n = len(pattern)
    plan = [c for section in spec['form'] for c in spec['sections'][section]['cycles']
            for _ in range(spec['sections'][section].get('repeat', 1))]
    if cycles:
        plan = (plan * (cycles // len(plan) + 1))[:cycles]
    strokes, chords = [], []
    for c, cycle in enumerate(plan):
        t0 = start + c * n * slot
        for item in cycle.split():
            chord, at = item.split('@')
            chords.append((t0 + (int(at) - 1) * slot, spec.get('substitutions', {}).get(chord, chord)))
        for k, ch in enumerate(pattern):
            if ch != '.':
                strokes.append((t0 + k * slot, 'M' if ch == 'm' else ch.upper()))
    merged = [chords[0]] + [b for a, b in zip(chords, chords[1:]) if b[1] != a[1]]
    return spec, strokes, merged, slot


def frets_of(fingering):
    frets = [0, 0, 0, 0]
    for _, s, n in fingering:
        frets[STRING_NAMES.index(s)] = max(frets[STRING_NAMES.index(s)], n)
    return frets


def play(name, cycles=None, run_dir=RUN, out=None, bpm=None, early=0., settle=SETTLE, feedforward=FEEDFORWARD,
         arm_gain=ARM_GAIN, video=False, fps=30, lookahead=None, shift_mm=(0., 0., 0.)):
    import sound_rule
    import swing
    import strum.fretting as fretting
    import strum.planner as planner
    from strum import bimanual
    Hand = install()
    spec, strokes, chords, slot = compile_song(name, cycles, bpm=bpm)
    summary = json.loads((run_dir / 'summary.json').read_text())
    from strum.ukulele import profile
    p = profile(summary['profile'])
    route = [c for _, c in chords]
    names = list(dict.fromkeys(route))
    models, controls, fingers, depths = {}, {}, {}, {}
    for chord in names:
        record = summary['chords'][chord]
        sound = json.loads((run_dir / 'sound.json').read_text())['chords'][chord]
        if not sound['pass']:
            raise ValueError(f'{chord} is not in the frozen table (fails the sound rule)')
        models[chord] = fretting.load(run_dir / chord / 'scene.xml')
        controls[chord] = models[chord][1].ctrl.copy()
        fingers[chord] = record['fingering']
        depths[chord] = record['press_depth_m']
    m0 = models[route[0]][0]
    for chord in names[1:]:
        other = models[chord][0]
        for field in ('body_pos', 'body_quat', 'geom_size', 'geom_solref', 'jnt_range', 'actuator_gainprm'):
            np.testing.assert_allclose(getattr(m0, field), getattr(other, field), atol=1e-12, err_msg=f'{chord} {field}')
    # The planner's waypoints for every consecutive pair (its timing is replaced below).
    sequence, _ = planner.plan(Hand(m0, p), controls, fingers, depths, route, 1)
    # Two hands in one scene: the first chord's scene plus the swinging strumming hand.
    swing.install(swing.TILT)
    if video:                           # the upright concert-ukulele scene, as in render_demo.py (physics unchanged)
        global _LOOKS
        import look
        import upright
        if not _LOOKS:
            upright.install()
            look.install()
            _LOOKS = True
    m, d, _ = bimanual.compose(run_dir / route[0] / 'scene.xml', ROOT, p if video else None)
    left = len(controls[route[0]])
    if any(shift_mm):                   # test: the ukulele moved, the fretting hand not told (open-loop plan)
        uke_body = m.body('ukulele').id
        U = d.xmat[uke_body].reshape(3, 3).copy()
        m.body_pos[uke_body] += U @ (np.array(shift_mm) / 1000.)
        mujoco.mj_forward(m, d)
    if arm_gain != 1.:
        # A stiffer arm no longer sags under the hand's weight, so it is commanded to where the calibrated (soft) arm
        # actually settled for each chord (its joint position), not to the soft arm's command.
        arm = [i for i in range(left) if any(k in m.actuator(i).name for k in ('WRJ', 'slide', 'shift', 'lift'))]
        joint_adr = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in arm]
        settled = {c: (models[c][1].ctrl[arm].copy(), models[c][1].qpos[joint_adr].copy()) for c in names}
        for key, value in controls.items():
            nearest = min(names, key=lambda c: np.abs(value[arm] - settled[c][0]).max())
            value[arm] = value[arm] + settled[nearest][1] - settled[nearest][0]
    if arm_gain != 1.:                  # stronger arm placement motors: stiffness and force x gain, damping x sqrt
        for i in range(left):
            if any(k in m.actuator(i).name for k in ('WRJ', 'slide', 'shift', 'lift')):
                m.actuator_gainprm[i, 0] *= arm_gain
                m.actuator_biasprm[i, 1] *= arm_gain
                m.actuator_biasprm[i, 2] *= np.sqrt(arm_gain)
                m.actuator_forcerange[i] *= arm_gain
    for key, value in list(controls.items()):
        full = d.ctrl.copy()
        full[:left] = value[:left]
        controls[key] = full
    held = lambda t: frets_of(fingers[next(c for tt, c in reversed(chords) if tt <= t + 1e-9)])
    strummer = sp.PatternStrummer(m, d, swing.strumming_profile(), held, strokes)

    # Timeline of fretting-hand segments: (t0, t1, from key, to key).
    segments, t = [], 0.
    steps = [x for x in sequence if not x[0].startswith('hold_')]
    changes = []
    i = 0
    for k, (tb, chord) in enumerate(chords[1:], start=1):
        a = chords[k - 1][1]
        before = [s for s in strokes if s[0] < tb]
        last = before[-1] if before else None
        free = (last[0] + (0. if last[1] == 'M' else strummer.sweep + strummer.lead)) if last else tb - .5
        free -= early                                  # start the change before the last stroke ends
        if lookahead is not None:                      # the next chord is announced only lookahead s before it is due
            free = max(free, tb - lookahead)
        first = next(s for s in strokes if s[0] >= tb - 1e-9)
        end = first[0] - strummer.lead - GUARD - settle   # the stroke reaches the strings' zone at its onset
        parts = []
        while i < len(steps) and not steps[i][0].startswith(('move_', 'press_')):
            parts.append(steps[i]); i += 1                # lift
        parts.append(steps[i]); parts.append(steps[i + 1]); i += 2   # move, press
        weights = ([SPLIT[0]] if len(parts) == 3 else []) + list(SPLIT[1:])
        window = end - free
        t0 = free
        for (label, _, src, dst), w in zip(parts, weights):
            t1 = t0 + window * w / sum(weights)
            segments.append((t0, t1, src, dst))
            t0 = t1
        arm_idx = [i for i in range(left) if any(k in m0.actuator(i).name for k in ('WRJ', 'slide', 'shift', 'lift'))]
        delta = {m0.actuator(i).name: float(controls[chord][i] - controls[a][i]) for i in arm_idx
                 if abs(controls[chord][i] - controls[a][i]) > 1e-4}
        # The benchmark's test factor: the arm moves if the forearm slides over 1 mm or the wrist turns over 0.02 rad.
        moves = any(abs(v) > (WRIST_MOVE if 'WRJ' in k else SLIDE_MOVE) for k, v in delta.items())
        changes.append({'from': a, 'to': chord, 'change_starts_s': free, 'window_s': window,
                        'first_stroke_s': first[0], 'arm_move': moves, 'arm_delta': delta})
    duration = strokes[-1][0] + .6

    def command(t):
        key = route[0]
        for t0, t1, src, dst in segments:
            if t < t0:
                return controls[key]
            if t <= t1:
                u = (t - t0) / (t1 - t0)
                b = u * u * (3 - 2 * u)
                return (1 - b) * controls[src] + b * controls[dst]
            key = dst
        return controls[key]

    edges = [0.] + fret_positions(p.scale_length, p.n_frets)
    uke = m.body('ukulele').id
    string_ids = {m.geom('string_' + s).id: s for s in STRING_NAMES}
    hand = {g: m.body(int(m.geom_bodyid[g])).name.removeprefix('lh_') for g in range(m.ngeom)
            if m.body(int(m.geom_bodyid[g])).name.startswith('lh_')}
    sounding = []                          # (t, frets or None per string)
    trace = []                             # (t, left-hand command, left-hand actuator lengths)
    every = max(1, int(round(.005 / m.opt.timestep)))
    step = 0
    frames, writer, next_frame = None, None, 0.
    if video:
        import imageio.v2 as imageio
        import upright
        out_dir = (out or ROOT / f'outputs/songs/{name}') / 'video'
        out_dir.mkdir(parents=True, exist_ok=True)
        silent = out_dir / 'silent.mp4'
        writer = imageio.get_writer(silent, fps=fps, codec='libx264', quality=8, macro_block_size=8)
        m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
        m.site_rgba[:, 3] = 0
        renderer = mujoco.Renderer(m, 720, 1280)
        camera = mujoco.MjvCamera()
        upright.front_camera(camera, m, d, distance=.8)
    while d.time < duration:
        now_t = float(d.time) + m.opt.timestep
        c = command(now_t)
        if feedforward:
            c = c + feedforward * (command(now_t + 1e-3) - command(now_t - 1e-3)) / 2e-3
            limited = m.actuator_ctrllimited[:left].astype(bool)
            c[:left][limited] = np.clip(c[:left][limited], m.actuator_ctrlrange[:left][limited, 0], m.actuator_ctrlrange[:left][limited, 1])
        d.ctrl[:left] = c[:left]
        strummer.control(d)
        mujoco.mj_step(m, d)
        strummer.observe(d)
        if not np.isfinite(d.qpos).all():
            break
        step += 1
        if writer is not None and d.time >= next_frame:
            renderer.update_scene(d, camera)
            writer.append_data(renderer.render())
            next_frame += 1 / fps
        if step % every == 0:
            trace.append((float(d.time), c[:left].copy(), d.actuator_length[:left].copy()))
            now = sound_rule.sounding(m, d, p, edges, uke, string_ids, hand)
            sounding.append((float(d.time), [now[s][0] for s in STRING_NAMES]))

    if writer is not None:
        import sound
        writer.close()
        renderer.close()
        audio = sound.synth(strummer.actual, [mu['time_s'] for mu in strummer.mutes], float(d.time))
        wav = sound.write_wav(out_dir / 'sound.wav', audio[:int(float(d.time) * sound.RATE)])
        final = sound.mux(silent, wav, out_dir / f"{name}-{spec['bpm']:g}bpm.mp4")   # one file: picture and sound
        silent.unlink()
        wav.unlink()
        print('Video with sound:', final, flush=True)
    # Ready margin per change: the new chord sounds right from t_ready until the next stroke's first string.
    share_g = (string_y(p, 0, strummer.x) - strummer.y0) / (strummer.y1 - strummer.y0)
    for change in changes:
        target = frets_of(fingers[change['to']])
        hit = change['first_stroke_s'] + strummer.sweep * share_g      # downstroke reaches the G string
        ready = None
        for t, frets in sounding:
            if t < change['change_starts_s']:
                continue
            if t > hit:
                break
            if frets == target:
                ready = t if ready is None else ready
            else:
                ready = None
        change['ready_s'] = ready
        change['ready_margin_ms'] = None if ready is None else (hit - ready) * 1000
        # When it does sound right, even if late: first moment after the change starts from which it stays right
        # for at least 0.1 s (or to the end of the run).
        settled, run_start = None, None
        for t, frets in sounding:
            if t < change['change_starts_s']:
                continue
            if frets == target:
                run_start = t if run_start is None else run_start
                if t - run_start >= .1:
                    settled = run_start
                    break
            else:
                run_start = None
        change['sounds_right_from_s'] = settled
        change['after_change_start_ms'] = None if settled is None else (settled - change['change_starts_s']) * 1000
    result = strummer.summary()
    result |= {'song': name, 'bpm': spec['bpm'], 'pattern': spec['pattern'], 'cycles': cycles,
               'route': route, 'changes': changes,
               'changes_ready': sum(c['ready_s'] is not None for c in changes), 'changes_total': len(changes),
               'tightest_window_ms': min(c['window_s'] for c in changes) * 1000 if changes else None,
               'early_s': early, 'settle_s': settle, 'feedforward_s': feedforward, 'arm_gain': arm_gain, 'lookahead_s': lookahead, 'shift_mm': list(shift_mm), 'calibration': os.path.relpath(run_dir, ROOT).replace(os.sep, '/')}
    label = (f"{Path(run_dir).name}-bpm{spec['bpm']}-early{early * 1000:.0f}-settle{settle * 1000:.0f}"
             f"-ff{feedforward * 1000:.0f}-arm{arm_gain:g}"
             + (f'-look{lookahead * 1000:.0f}' if lookahead is not None else '')
             + (f'-shift{shift_mm[0]:g}_{shift_mm[1]:g}_{shift_mm[2]:g}' if any(shift_mm) else ''))
    out = out or ROOT / f'outputs/songs/{name}' / label
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(result, indent=2, default=float) + '\n')
    np.savez_compressed(out / 'trace.npz', t=np.array([x[0] for x in trace]), command=np.array([x[1] for x in trace]),
                        length=np.array([x[2] for x in trace]), names=np.array([m.actuator(i).name for i in range(left)]))
    (out / 'expected_notes.json').write_text(json.dumps(strummer.expected, indent=1, default=float))
    (out / 'detected_notes.json').write_text(json.dumps(strummer.actual, indent=1, default=float))
    (out / 'mutes.json').write_text(json.dumps([mu['time_s'] for mu in strummer.mutes], default=float))
    n = result['notes']
    print(f"{name} {spec['bpm']:.0f} BPM, early {early * 1000:.0f} ms, settle {settle * 1000:.0f} ms, feed-forward {feedforward * 1000:.0f} ms, arm x{arm_gain:g}, look-ahead {'all' if lookahead is None else f'{lookahead * 1000:.0f} ms'}, shift {list(shift_mm)} mm: notes F1 {n['f1']:.3f} (missed {n['fn']}, extra {n['fp']}), onset "
          f"{result['mean_signed_onset_error_ms'] or 0:+.1f} ms; chord changes ready on cue "
          f"{result['changes_ready']}/{result['changes_total']}, tightest window {result['tightest_window_ms']:.0f} ms",
          flush=True)
    for ch in changes:
        margin = (f"NOT READY (sounds right {ch['after_change_start_ms']:.0f} ms after the change starts)"
                  if ch['ready_s'] is None and ch['after_change_start_ms'] is not None else
                  'NOT READY (never sounds right)' if ch['ready_s'] is None else f"ready {ch['ready_margin_ms']:5.0f} ms early")
        arm = ' arm moves' if ch['arm_move'] else ''
        print(f"  {ch['from']:>6} -> {ch['to']:<6} window {ch['window_s'] * 1000:5.0f} ms  {margin}{arm}", flush=True)
    print('Saved', out / 'summary.json', flush=True)
    return result


def main():
    a = argparse.ArgumentParser()
    a.add_argument('song')
    a.add_argument('--cycles', type=int, help='number of pattern cycles to play (default: the whole form)')
    a.add_argument('--bpm', type=float, nargs='+', default=[None], help='tempo override(s)')
    a.add_argument('--early', type=float, nargs='+', default=[0.], help='s each change starts before the last stroke ends')
    a.add_argument('--settle', type=float, nargs='+', default=[SETTLE], help='s the press finishes before the stroke')
    a.add_argument('--feedforward', type=float, nargs='+', default=[FEEDFORWARD], help='s of velocity feed-forward')
    a.add_argument('--arm-gain', type=float, nargs='+', default=[ARM_GAIN], help='wrist and forearm motor stiffness x')
    a.add_argument('--run', type=Path, default=RUN, help='calibration to play from (default: the frozen table)')
    a.add_argument('--video', action='store_true', help='record a real-time video with sound (upright concert look)')
    a.add_argument('--lookahead', type=float, nargs='+', default=[None], help='s before a change that the next chord is known')
    a.add_argument('--shift-mm', type=float, nargs=3, action='append', help='move the ukulele (x along strings, y across, z off the fretboard)')
    a = a.parse_args()
    for bpm in a.bpm:
        for early in a.early:
            for settle in a.settle:
                for ff in a.feedforward:
                    for g in a.arm_gain:
                        for look in a.lookahead:
                            for shift in (a.shift_mm or [(0., 0., 0.)]):
                                play(a.song, a.cycles, a.run, bpm=bpm, early=early, settle=settle, feedforward=ff,
                                     arm_gain=g, video=a.video, lookahead=look, shift_mm=tuple(shift))


if __name__ == '__main__':
    main()
