"""Strum patterns at any tempo for the swinging strumming hand (step 1 of the demo plan; user, 2026-11-28).

The swinging hand of swing.py plays a fixed down-up-down at 70 BPM, with a 0.3 s sweep across the strings and a
0.9 s silent return; that cannot play eighth-note patterns at 102-138 BPM. PatternStrummer plays any pattern:

  * A pattern is a string of eighth-note slots: D/d downstroke, U/u upstroke, m mute, '.' nothing. Upper and lower
    case mean firm and soft in the charts; the hand plays both the same way (intensity is not modelled yet).
  * Stroke: the strum point sweeps across the strings at a fixed speed (SWEEP seconds from just before the G string to
    just past the A string, whatever the tempo), entering OVERSHOOT before the strings and leaving OVERSHOOT after.
  * Between strokes: if the next stroke starts where the hand is, it waits; otherwise a silent return: the stage lifts
    the hand LIFT off the strings while the swing carries it over, landing just before the next stroke.
  * Mute (user, 2026-11-28, Stand By Me D.mD..m.): the hand comes down onto all four strings at the slot time, rests
    there MUTE_HOLD, and lifts. Where and how deep is measured once per scene: the lateral position and the smallest
    drop at which a part of the hand touches every string.

Right-hand/string collisions are off in this project (strings are rigid), so notes and mutes are geometric: a note is
a crossing of a string line within 2 mm height (strum.strumming), a mute is every string within TOUCH of a
right-hand collision shape. The fretting hand holds one chord throughout (chord changes come with the song compiler).

    .venv/Scripts/python experiments/hand_pose/strum_patterns.py --songs all --chord C --cycles 4
    .venv/Scripts/python experiments/hand_pose/strum_patterns.py --songs viva-la-vida --sweep .03 .05 .08
writes outputs/strum-patterns/<run>/summary.json and prints one line per song and setting.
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

import swing  # noqa: E402
import strum.bimanual as bimanual  # noqa: E402
import strum.strumming as strumming  # noqa: E402
from strum.ukulele import OPEN_MIDI, STRING_NAMES, string_y  # noqa: E402

SONGS = {   # pattern (eighth-note slots, repeated) and tempo; sources in docs/roadmap.md
    'viva-la-vida': ('d.d.d.dd.d.dd.d.', 138),
    'stand-by-me': ('D.mD..m.', 118),
    'riptide': ('D.D..UDU', 102),
    'fly-me-to-the-moon': ('D.DU.UDU', 120),            # proposed (island strum), not confirmed by the user
    'cant-help-falling-in-love': ('D.dudu', 67),        # 3/4: six eighth-note slots per bar
}
BENCHMARK = {   # the RL benchmark's patterns (manifests/benchmark_v1.json) at its fastest tempo
    'benchmark-P1': ('D.D.D.D.', 110),
    'benchmark-P2': ('DUDUDUDU', 110),
    'benchmark-P3': ('D.DU.UDU', 110),
}
SWEEP = .05          # s across the strings (y0 to y1: 9 mm before the G string to 9 mm past the A string)
OVERSHOOT = .01      # m the swing runs before and after that span
LIFT = .008          # m the hand lifts for a silent return (notes need the strum point within 2 mm)
LAND = .025          # s to come down onto the strings for a mute, and to leave them
MUTE_HOLD = .06      # s the hand rests on the strings
TOUCH = .0002        # m: a string counts as touched within this distance of a right-hand collision shape
RETURN_MAX = .25     # s: a silent return takes at most this long, ending just before the next stroke
START = .5           # s before the first slot
ADVANCE = .014       # s the commands run ahead of the plan: cancels the swing's 12-14 ms lag (measured 2026-11-28)


def slot_events(pattern, bpm, cycles, start=START):
    slot = 60 / bpm / 2
    out = []
    for c in range(cycles):
        for k, ch in enumerate(pattern):
            if ch != '.':
                out.append((start + (c * len(pattern) + k) * slot, 'M' if ch == 'm' else ch.upper()))
    return out


def smooth(u):
    u = min(max(u, 0.), 1.)
    return u * u * (3 - 2 * u)


class PatternStrummer(swing.SwingStrummer):
    def __init__(self, m, d, p, frets, events, sweep=SWEEP, overshoot=OVERSHOOT, lift=LIFT, mute_hold=MUTE_HOLD,
                 advance=ADVANCE):
        super().__init__(m, d, p, [])                     # no holds: no default strokes
        self.sweep, self.lift = sweep, lift
        self.speed = (self.y1 - self.y0) / sweep
        self.top, self.bottom = self.y0 - overshoot, self.y1 + overshoot
        self.lead = overshoot / self.speed
        self.right = [g for g in range(m.ngeom) if m.geom_contype[g]
                      and m.body(int(m.geom_bodyid[g])).name.startswith('strum_rh_')]
        self.strings = [m.geom('string_' + s).id for s in STRING_NAMES]
        self.stage_q = m.joint('right_stage_z').qposadr[0]
        self.mute_y, self.drop = self.find_mute(m, d) if any(k == 'M' for _, k in events) else (None, None)
        q_top = self.angle_for(self.top)                   # start at the top, beyond the G string
        d.qpos[self.hinge_q] = q_top
        d.ctrl[self.hinge_act] = q_top
        mujoco.mj_forward(m, d)
        self.previous = self.local(d.site('right_strum_tip').xpos)
        self.moves, self.expected, self.mutes = [], [], []
        for t, kind in events:
            if kind in 'DU':
                a, b = (self.top, self.bottom) if kind == 'D' else (self.bottom, self.top)
                self.moves.append((t - self.lead, t + sweep + self.lead, a, b, 0., 0., 'stroke'))
                now = frets(t) if callable(frets) else frets       # a song passes the chord held at time t
                for i, s in enumerate(STRING_NAMES):
                    share = (string_y(p, i, self.x) - self.y0) / (self.y1 - self.y0)
                    self.expected.append({'string': s, 'pitch': OPEN_MIDI[i] + now[i], 'direction': kind,
                                          'onset_s': t + sweep * (share if kind == 'D' else 1 - share)})
            else:
                y, z = self.mute_y, -self.drop
                self.moves += [(t - LAND, t, y, y, lift, z, 'down'), (t, t + mute_hold, y, y, z, z, 'rest'),
                               (t + mute_hold, t + mute_hold + LAND, y, y, z, lift, 'up')]
                self.mutes.append({'time_s': t, 'closest_mm': {s: np.inf for s in STRING_NAMES}})
        self.short_returns, self.track = [], []
        self.advance = advance

    def string_gaps(self, m, d):
        gaps = {}
        for s, sg in zip(STRING_NAMES, self.strings):
            gaps[s] = min(mujoco.mj_geomDistance(m, d, g, sg, .01, np.zeros(6)) for g in self.right)
        return gaps

    def find_mute(self, m, d):
        """Lateral position and smallest drop (below the strum height) at which the hand touches every string."""
        saved_q, saved_z = d.qpos[self.hinge_q], d.qpos[self.stage_q]
        best = None
        for y in np.linspace(self.y0, self.y1, 9):
            d.qpos[self.hinge_q] = self.angle_for(y)
            for drop in np.arange(0., .012, .00025):
                d.qpos[self.stage_q] = self.stage_home[2] - drop
                mujoco.mj_forward(m, d)
                if max(self.string_gaps(m, d).values()) <= TOUCH:
                    if best is None or drop < best[1]:
                        best = (float(y), float(drop))
                    break
        d.qpos[self.hinge_q], d.qpos[self.stage_q] = saved_q, saved_z
        mujoco.mj_forward(m, d)
        if best is None:
            raise RuntimeError('No hand position touches all four strings within 12 mm of drop')
        return best

    def control(self, d):
        t = float(d.time) + self.m.opt.timestep + self.advance
        y, z = self.plan(t)
        y2, _ = self.plan(t + 1e-3)
        q, q2 = self.angle_for(y), self.angle_for(y2)
        d.ctrl[self.hinge_act] = q + (swing.SWING_KV / swing.SWING_KP) * (q2 - q) / 1e-3
        d.ctrl[self.act] = self.stage_home
        d.ctrl[self.stage_z] = self.stage_home[2] + z

    def plan(self, t):
        """Desired strum-point y and stage height offset at time t."""
        prev_end, prev_y, prev_z = None, self.top, 0.
        for begin, end, ya, yb, za, zb, kind in self.moves:
            if t < begin:
                if abs(prev_y - ya) < 1e-9 and abs(prev_z - za) < 1e-9:
                    return ya, za
                r1 = begin - .005
                r0 = max(prev_end if prev_end is not None else r1 - RETURN_MAX, r1 - RETURN_MAX)
                if r1 - r0 < .02:
                    self.short_returns.append(begin)
                    r0 = r1 - .02
                u = (t - r0) / (r1 - r0)
                if u <= 0:
                    return prev_y, prev_z
                s = smooth(u)
                bump = self.lift * np.sin(np.pi * min(u, 1.)) ** .5 if abs(ya - prev_y) > 1e-9 else 0.
                return prev_y + s * (ya - prev_y), prev_z + s * (za - prev_z) + bump
            if t <= end:
                u = (t - begin) / (end - begin)
                if kind == 'stroke':
                    return ya + (yb - ya) * u, 0.
                return ya, za + (zb - za) * smooth(u)
            prev_end, prev_y, prev_z = end, yb, zb
        return prev_y, prev_z

    def observe(self, d):
        super().observe(d)
        t = float(d.time)
        y, _ = self.plan(t)
        if any(begin <= t <= end and kind == 'stroke' for begin, end, *_, kind in self.moves):
            self.track.append(abs(self.local(d.site('right_strum_tip').xpos)[1] - y))
        for mute in self.mutes:
            if mute['time_s'] - .02 <= t <= mute['time_s'] + MUTE_HOLD:
                for s, gap in self.string_gaps(self.m, d).items():
                    mute['closest_mm'][s] = min(mute['closest_mm'][s], gap * 1000)

    def summary(self):
        notes = strumming.score(self.expected, self.actual)
        onset = [a['onset_s'] for a in self.actual]
        muted = [all(v <= TOUCH * 1000 for v in mu['closest_mm'].values()) for mu in self.mutes]
        signed = []
        for a in self.actual:
            near = [a['onset_s'] - e['onset_s'] for e in self.expected
                    if e['string'] == a['string'] and e['direction'] == a['direction'] and abs(a['onset_s'] - e['onset_s']) <= .05]
            if near:
                signed.append(min(near, key=abs))
        return {'notes': notes, 'mean_signed_onset_error_ms': float(np.mean(signed) * 1000) if signed else None,
                'onset_error_range_ms': [float(min(signed) * 1000), float(max(signed) * 1000)] if signed else None,
                'expected_notes': len(self.expected), 'detected_notes': len(onset),
                'mutes': len(self.mutes), 'mutes_touching_all_strings': int(sum(muted)),
                'mute_position': None if self.mute_y is None else {'y_mm': self.mute_y * 1000,
                                                                   'drop_mm': self.drop * 1000},
                'deepest_mute_overlap_mm': min((min(mu['closest_mm'].values()) for mu in self.mutes), default=None),
                'returns_squeezed': len(set(self.short_returns)),
                'max_tracking_error_mm': float(max(self.track) * 1000) if self.track else None}


def run(song, pattern, bpm, chord, cycles, sweep, run_dir, advance=ADVANCE):
    import strum.fretting as fretting
    scene = run_dir / chord / 'scene.xml'
    record = json.loads((run_dir / 'summary.json').read_text())['chords'][chord]
    frets = [0, 0, 0, 0]
    for _, s, n in record['fingering']:
        frets[STRING_NAMES.index(s)] = max(frets[STRING_NAMES.index(s)], n)
    swing.install(swing.TILT)
    m, d, _ = bimanual.compose(scene, ROOT)
    p = swing.strumming_profile()
    events = slot_events(pattern, bpm, cycles)
    strummer = PatternStrummer(m, d, p, frets, events, sweep=sweep, advance=advance)
    end = events[-1][0] + .6
    while d.time < end:
        strummer.control(d)
        mujoco.mj_step(m, d)
        strummer.observe(d)
        if not np.isfinite(d.qpos).all():
            break
    out = strummer.summary()
    slot = 60 / bpm / 2
    out |= {'song': song, 'pattern': pattern, 'bpm': bpm, 'slot_s': slot, 'cycles': cycles, 'chord': chord,
            'sweep_s': sweep, 'advance_s': advance, 'overshoot_m': OVERSHOOT, 'lift_m': LIFT, 'mute_hold_s': MUTE_HOLD,
            'timestep_s': m.opt.timestep, 'scene': os.path.relpath(scene, ROOT).replace(os.sep, '/')}
    return out


def line(r):
    n = r['notes']
    text = (f"{r['song']:26s} {r['pattern']:17s} {r['bpm']:3d} BPM  sweep {r['sweep_s'] * 1000:3.0f} ms  "
            f"advance {r['advance_s'] * 1000:3.0f} ms  "
            f"notes F1 {n['f1']:.3f} (missed {n['fn']}, extra {n['fp']})  onset error "
            f"{r['mean_signed_onset_error_ms'] or 0:+.1f} ms (range {r['onset_error_range_ms'][0]:+.0f} to {r['onset_error_range_ms'][1]:+.0f})  tracking <= {r['max_tracking_error_mm'] or 0:.1f} mm  "
            f"squeezed returns {r['returns_squeezed']}")
    if r['mutes']:
        text += f"  mutes {r['mutes_touching_all_strings']}/{r['mutes']} (drop {r['mute_position']['drop_mm']:.2f} mm)"
    return text


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--songs', nargs='+', default=['all'])
    a.add_argument('--chord', default='C')
    a.add_argument('--cycles', type=int, default=4)
    a.add_argument('--sweep', type=float, nargs='+', default=[SWEEP])
    a.add_argument('--advance', type=float, nargs='+', default=[ADVANCE], help='s the commands run ahead')
    a.add_argument('--run', type=Path, default=ROOT / 'outputs/holds-final', help='calibration whose held chord is used')
    a.add_argument('--output', type=Path, default=ROOT / 'outputs/strum-patterns/latest')
    a = a.parse_args()
    songs = list(SONGS) if a.songs == ['all'] else list(BENCHMARK) if a.songs == ['benchmark'] else a.songs
    results = []
    for song in songs:
        pattern, bpm = (SONGS | BENCHMARK)[song]
        for sweep in a.sweep:
            for advance in a.advance:
                r = run(song, pattern, bpm, a.chord, a.cycles, sweep, a.run, advance)
                results.append(r)
                print(line(r), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'summary.json').write_text(json.dumps(results, indent=2, default=float) + '\n')
    print('Saved', a.output / 'summary.json')


if __name__ == '__main__':
    main()


def video(song, chord='C', cycles=1, slow=4, fps=30, run_dir=ROOT / 'outputs/holds-final', out=None):
    """Slow-motion clip of one song's pattern: front view (strokes across the strings) beside a side view (lift and
    mute heights), with the current slot and action written on each frame."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    import look
    import upright
    from strum.ukulele import profile
    pattern, bpm = (SONGS | BENCHMARK)[song]
    record = json.loads((run_dir / 'summary.json').read_text())['chords'][chord]
    frets = [0, 0, 0, 0]
    for _, s, n in record['fingering']:
        frets[STRING_NAMES.index(s)] = max(frets[STRING_NAMES.index(s)], n)
    swing.install(swing.TILT)
    upright.install()
    look.install()
    p = profile('ek')
    m, d, _ = bimanual.compose(run_dir / chord / 'scene.xml', ROOT, p)
    events = slot_events(pattern, bpm, cycles)
    strummer = PatternStrummer(m, d, swing.strumming_profile(), frets, events)
    w, h = 640, 544
    m.vis.global_.offwidth, m.vis.global_.offheight = 2 * w, h
    m.site_rgba[:, 3] = 0
    renderer = mujoco.Renderer(m, h, w)
    front, side = mujoco.MjvCamera(), mujoco.MjvCamera()
    U = strummer.rotation
    centre = strummer.origin + U @ np.array([strummer.x, (strummer.y0 + strummer.y1) / 2, strummer.z])
    for cam, sign in ((front, 1), (side, -1)):      # 75 degrees off the fretboard normal, from the neck / bridge side
        f = -U[:, 2] * np.cos(np.radians(75)) + sign * U[:, 0] * np.sin(np.radians(75))
        cam.lookat[:] = centre
        cam.distance = .22
        cam.azimuth = float(np.degrees(np.arctan2(f[1], f[0])))
        cam.elevation = float(np.degrees(np.arcsin(np.clip(f[2], -1, 1))))
    out = out or ROOT / f'outputs/strum-patterns/{song}-slow{slow}x.mp4'
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(out, fps=fps, codec='libx264', quality=8, macro_block_size=8)
    slot = 60 / bpm / 2
    end = events[-1][0] + .5
    next_frame = 0.
    while d.time < end:
        strummer.control(d)
        mujoco.mj_step(m, d)
        strummer.observe(d)
        if d.time >= next_frame:
            frames = []
            for cam in (front, side):
                renderer.update_scene(d, cam)
                frames.append(renderer.render())
            image = Image.fromarray(np.concatenate(frames, axis=1))
            draw = ImageDraw.Draw(image)
            k = int((d.time - START) // slot)
            now = pattern[k % len(pattern)] if 0 <= k < cycles * len(pattern) else ' '
            label = {'D': 'DOWN', 'd': 'down (soft)', 'U': 'UP', 'u': 'up (soft)', 'm': 'MUTE', '.': '-'}.get(now, '')
            cells = ''.join(f'[{c}]' if i == k % len(pattern) and 0 <= k < cycles * len(pattern) else f' {c} '
                            for i, c in enumerate(pattern))
            draw.rectangle([0, 0, 2 * w, 58], fill=(255, 255, 255))
            draw.text((12, 6), f'{song}  {bpm} BPM  shown {slow}x slower   t = {d.time:5.2f} s', fill=(0, 0, 0))
            draw.text((12, 22), f'pattern: {cells}', fill=(0, 0, 0))
            draw.text((12, 38), f'slot {k % len(pattern) + 1 if k >= 0 else "-"}: {label}', fill=(160, 20, 20))
            draw.text((12, h - 18), 'from the neck side: fingertips over the strings', fill=(255, 255, 255))
            draw.text((w + 12, h - 18), 'from the bridge side: strings under the fingers', fill=(255, 255, 255))
            writer.append_data(np.asarray(image))
            next_frame += 1 / (fps * slow)
    writer.close()
    renderer.close()
    print('wrote', out, flush=True)
    return out
