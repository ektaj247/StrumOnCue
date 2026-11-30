"""Strumming with real contact (user, 2026-11-29: "incorporate realistic contact in strumming for all those points that
are not close to reality"). Experiment beside strum_patterns.py, which stays the working strummer.

What changes against strum_patterns.PatternStrummer:
  * The strumming fingers and the strings now touch: explicit contact pairs between each finger segment of the
    strumming hand and each string (frictionless, own softness), so the fretting hand's contacts are unchanged. The
    stroke runs DEPTH below the string tops instead of 0.7 mm above them, so the fingers press each string and slip off
    it (the string is rigid, so it cannot move aside; the soft contact lets the finger pass, resisting while it does).
  * Notes come from contact, not geometry: a string is plucked when a finger that pressed it with at least ON_N lets go
    while moving across the strings. Loudness: the peak force of that press.
  * Mutes are real contact: the hand comes down until its fingers press every string, and the mute counts when every
    string carries at least ON_N during it.
  * Soft strokes (lowercase d/u) run at SOFT_DEPTH, shallower than firm ones, so they press less (quieter).
Still not like a player: the swing is an elbow hinge, not wrist and forearm rotation; the string is rigid.

    .venv/Scripts/python experiments/hand_pose/strum_contact.py --songs riptide stand-by-me viva-la-vida --depth .001 .002
"""
import argparse
import functools
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import strum_patterns as sp  # noqa: E402
import swing  # noqa: E402
import strum.bimanual as bimanual  # noqa: E402
import strum.strumming as strumming  # noqa: E402
from strum.ukulele import OPEN_MIDI, STRING_NAMES, string_y  # noqa: E402

PARTS = [f'strum_rh_{f}{p}_geom_1' for f in ('ff', 'mf', 'rf', 'lf') for p in ('proximal', 'middle', 'distal')]
SOLREF = (.02, 1.)           # the strings' own softness (scene default)
SOLIMP = (.9, .95, .001, .5, 2.)
DEPTH = .002                 # firm strokes run this far below the string tops (2026-11-29: 1.5 and 2 mm tested)
SOFT_DEPTH = .0015           # soft strokes (lowercase): 3/4 of firm; half of firm missed strings
ON_N = .05                   # a press of at least this force counts as touching the string
MERGE_S = .06                # plucks of one string closer than this are one note (several fingers, one stroke)


def add_pairs(root, solref, solimp):
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    for part in PARTS:
        for s in STRING_NAMES:
            ET.SubElement(contact, 'pair', geom1=part, geom2=f'string_{s}', condim='1',
                          solref=' '.join(map(str, solref)), solimp=' '.join(map(str, solimp)))


def install(solref=SOLREF, solimp=SOLIMP):
    """Wrap the installed strumming hand so the composed scene gets the finger-string contact pairs. Call after
    swing.install (which replaces the hand builder); safe to call again."""
    original = bimanual.add_right_hand
    if getattr(original, 'contact_pairs', None) == (solref, solimp):
        return

    def wrapped(root, repo, *args, **kwargs):
        out = original(root, repo, *args, **kwargs)
        add_pairs(root, solref, solimp)
        return out

    wrapped.contact_pairs = (solref, solimp)
    bimanual.add_right_hand = wrapped


class ContactStrummer(sp.PatternStrummer):
    def __init__(self, m, d, p, frets, events, depth=DEPTH, soft_depth=SOFT_DEPTH, soft=None, **kw):
        self.depth_firm, self.depth_soft = depth, soft_depth
        self.soft_times = set(soft or [])
        super().__init__(m, d, p, frets, events, **kw)
        self.pair_strings = {}
        right = {m.geom(n).id for n in PARTS}
        for s in STRING_NAMES:
            self.pair_strings[m.geom('string_' + s).id] = s
        self.right_ids = right
        self.episodes, self.last_tip = {}, None
        self.plucks, self.mute_force = [], {}

    def find_mute(self, m, d):
        y, drop = super().find_mute(m, d)
        return y, drop + .001          # with contact the hand stops on the strings; press 1 mm further

    def plan(self, t):
        y, z = super().plan(t)
        for begin, end, *_, kind in self.moves:
            if kind == 'stroke' and begin <= t <= end:
                soft = any(abs(begin + self.lead - ts) < 1e-6 for ts in self.soft_times)
                return y, -(self.depth_soft if soft else self.depth_firm)
        return y, z

    def part_forces(self, d):
        """{(finger segment geom, string): normal force} for the finger-string pairs touching now."""
        out = {}
        wrench = np.zeros(6)
        for k, c in enumerate(d.contact[:d.ncon]):
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.right_ids and g2 in self.pair_strings or g2 in self.right_ids and g1 in self.pair_strings:
                part, string = (g1, g2) if g1 in self.right_ids else (g2, g1)
                mujoco.mj_contactForce(self.m, d, k, wrench)
                key = (part, self.pair_strings[string])
                out[key] = out.get(key, 0.) + max(0., float(wrench[0]))
        return out

    def observe(self, d):
        super().observe(d)                          # geometric notes still recorded, for comparison
        t = float(d.time)
        forces = self.part_forces(d)
        tip = self.local(d.site('right_strum_tip').xpos)
        lateral = abs(tip[1] - self.last_tip[1]) / self.m.opt.timestep if self.last_tip is not None else 0.
        self.last_tip = tip
        frets = None
        for key in set(self.episodes) | set(forces):
            f = forces.get(key, 0.)
            ep = self.episodes.get(key)
            if f >= ON_N:
                if ep is None:
                    ep = self.episodes[key] = {'peak': 0., 'impulse': 0.}
                ep['peak'] = max(ep['peak'], f)
                ep['impulse'] += f * self.m.opt.timestep
            elif ep is not None and f < ON_N / 2:
                del self.episodes[key]
                if lateral < .05:                     # lifted off without sweeping (end of a mute): no pluck
                    continue
                s = key[1]
                last = next((x for x in reversed(self.plucks) if x['string'] == s), None)
                if last is not None and t - last['onset_s'] < MERGE_S:     # same stroke, another finger: one note
                    last['peak_N'] = max(last['peak_N'], ep['peak'])
                    last['impulse_Ns'] += ep['impulse']
                    continue
                frets = frets or self.detected_frets(d)
                i = STRING_NAMES.index(s)
                self.plucks.append({'string': s, 'pitch': OPEN_MIDI[i] + frets[s], 'direction': self.stroke_dir(t),
                                    'onset_s': t, 'peak_N': ep['peak'], 'impulse_Ns': ep['impulse'],
                                    'detected_fret': frets[s]})
        per_string = {s: 0. for s in STRING_NAMES}
        for (_, s), f in forces.items():
            per_string[s] += f
        for mute in self.mutes:
            if mute['time_s'] <= t <= mute['time_s'] + sp.MUTE_HOLD:
                mf = self.mute_force.setdefault(mute['time_s'], {s: 0. for s in STRING_NAMES})
                for s in STRING_NAMES:
                    mf[s] = max(mf[s], per_string[s])

    def stroke_dir(self, t):
        best = min(self.moves, key=lambda mv: abs((mv[0] + mv[1]) / 2 - t) if mv[-1] == 'stroke' else 9e9)
        return 'D' if best[2] < best[3] else 'U'

    def detected_frets(self, d):
        """Fret each string is held at by the fretting hand (as strum.strumming.Strummer.observe works it out)."""
        from strum.ukulele import classify_contact
        m, p = self.m, self.p
        active = {s: {} for s in STRING_NAMES}
        wrench = np.zeros(6)
        for k, c in enumerate(d.contact[:d.ncon]):
            pair = {int(c.geom1), int(c.geom2)}
            sid = next((i for i in pair if i in self.string_ids), None)
            if sid is None:
                continue
            other = next((i for i in pair if i != sid), None)
            if other is None or not m.body(int(m.geom_bodyid[other])).name.startswith('lh_'):
                continue
            label = classify_contact(p, self.local(c.pos))
            if label is None or label[0] != self.string_ids[sid]:
                continue
            mujoco.mj_contactForce(m, d, k, wrench)
            s, n = label
            active[s][n] = active[s].get(n, 0.) + max(0., float(wrench[0]))
        return {s: max([n for n, f in active[s].items() if f >= .01], default=0) for s in STRING_NAMES}

    def summary(self):
        out = super().summary()
        contact_notes = strumming.score(self.expected, self.plucks)
        peaks = [x['peak_N'] for x in self.plucks]
        muted = [all(v >= ON_N for v in f.values()) for f in self.mute_force.values()]
        out |= {'contact_notes': contact_notes, 'plucks': len(self.plucks),
                'pluck_peak_N': [float(np.min(peaks)), float(np.median(peaks)), float(np.max(peaks))] if peaks else None,
                'contact_mutes_on_all_strings': f'{sum(muted)}/{len(muted)}',
                'mute_force_N': {str(round(t, 3)): {s: round(v, 3) for s, v in f.items()} for t, f in self.mute_force.items()}}
        return out


def run(song, chord='C', cycles=4, depth=DEPTH, run_dir=ROOT / 'outputs/holds-final'):
    import strum.fretting  # noqa: F401
    pattern, bpm = (sp.SONGS | sp.BENCHMARK)[song]
    record = json.loads((run_dir / 'summary.json').read_text())['chords'][chord]
    frets = [0, 0, 0, 0]
    for _, s, n in record['fingering']:
        frets[STRING_NAMES.index(s)] = max(frets[STRING_NAMES.index(s)], n)
    swing.install(swing.TILT)
    install()
    m, d, _ = bimanual.compose(run_dir / chord / 'scene.xml', ROOT)
    events = sp.slot_events(pattern, bpm, cycles)
    slot = 60 / bpm / 2
    soft = [sp.START + (c * len(pattern) + k) * slot for c in range(cycles) for k, ch in enumerate(pattern) if ch in 'du']
    st = ContactStrummer(m, d, swing.strumming_profile(), frets, events, depth=depth, soft_depth=depth * SOFT_DEPTH / DEPTH,
                         soft=soft)
    end = events[-1][0] + .6
    while d.time < end:
        st.control(d)
        mujoco.mj_step(m, d)
        st.observe(d)
        if not np.isfinite(d.qpos).all():
            break
    r = st.summary()
    r |= {'song': song, 'pattern': pattern, 'bpm': bpm, 'depth_m': depth, 'pairs': m.npair}
    by_kind = {}
    for x in st.plucks:
        near = min(events, key=lambda e: abs(e[0] - x['onset_s']))
        kind = 'soft' if any(abs(near[0] - s) < 1e-6 for s in soft) else 'firm'
        by_kind.setdefault(kind, []).append(x['peak_N'])
    r['peak_N_by_kind'] = {k: float(np.median(v)) for k, v in by_kind.items()}
    return r, st


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--songs', nargs='+', default=['riptide', 'stand-by-me', 'viva-la-vida'])
    a.add_argument('--depth', type=float, nargs='+', default=[DEPTH])
    a.add_argument('--cycles', type=int, default=4)
    a = a.parse_args()
    out = []
    for song in a.songs:
        for depth in a.depth:
            r, _ = run(song, cycles=a.cycles, depth=depth)
            out.append(r)
            g, c = r['notes'], r['contact_notes']
            print(f"{song:24s} depth {depth * 1000:.1f} mm  geometric F1 {g['f1']:.3f}  contact F1 {c['f1']:.3f} "
                  f"(missed {c['fn']}, extra {c['fp']}, onset {c['matched_mean_absolute_onset_error_ms'] or 0:.1f} ms)  "
                  f"pluck force min/median/max {r['pluck_peak_N']}  by kind {r['peak_N_by_kind']}  "
                  f"mutes {r['contact_mutes_on_all_strings']}", flush=True)
    path = ROOT / 'outputs/strum-patterns/contact'
    path.mkdir(parents=True, exist_ok=True)
    (path / 'summary.json').write_text(json.dumps(out, indent=2, default=float) + '\n')
    print('Saved', path / 'summary.json')


if __name__ == '__main__':
    main()
