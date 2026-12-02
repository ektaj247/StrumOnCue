"""A song as the two policies see it: timed strokes for the strumming hand, timed chord targets for the fretting hand,
and the notes both together should produce.

Same reading of manifests/songs/<song>.json as the scripted song player (experiments/hand_pose/song_player.py): the
pattern repeats once per cycle, and each cycle names the chord from each slot ("C@1 Dsus2@8"). The fretting target
switches to the next chord as soon as the last stroke on the old chord is over (swept past the last string, or lifted
off after a mute); the time from then to the next stroke is the change's window.
"""
import json
from dataclasses import dataclass, field

from ..rl.chords import ROOT, load_table
from ..rl_strum.scene import META
from ..ukulele import OPEN_MIDI, STRING_NAMES

SONGS = ROOT / 'manifests/songs'
START = .5                  # s before the first slot (the scripted player's start)
TAIL = .6                   # s after the last slot


@dataclass
class Song:
    name: str
    bpm: float
    pattern: str
    strokes: list = field(default_factory=list)      # [(t, 'D'|'U'|'M', soft)]
    chords: list = field(default_factory=list)       # [(slot time, chord)], consecutive repeats merged
    switches: list = field(default_factory=list)     # [(time the fretting target becomes chord, chord)]
    expected: list = field(default_factory=list)     # notes: {'string', 'pitch', 'direction', 'onset_s'}
    end_s: float = 0.

    def chord_at(self, t):
        return [c for s, c in self.chords if s <= t + 1e-9][-1]

    def windows(self):
        """[(from chord, to chord, switch time, next stroke time)] for every chord change."""
        out = []
        for (t_sw, chord), prev in zip(self.switches[1:], self.switches):
            first = min(t for t, _, _ in self.strokes if t >= t_sw)
            out.append((prev[1], chord, t_sw, first))
        return out


def compile_song(name, cycles=None, bpm=None, start=START):
    spec = json.loads((SONGS / f'{name}.json').read_text())
    bpm = bpm or spec['bpm']
    pattern, slot = spec['pattern'], 60. / bpm / 2.
    plan = [c for section in spec['form'] for c in spec['sections'][section]['cycles']
            for _ in range(spec['sections'][section].get('repeat', 1))]
    if cycles:
        plan = (plan * (cycles // len(plan) + 1))[:cycles]
    song = Song(name, bpm, pattern)
    chords = []
    for c, cycle in enumerate(plan):
        t0 = start + c * len(pattern) * slot
        for item in cycle.split():
            chord, at = item.split('@')
            chords.append((t0 + (int(at) - 1) * slot, spec.get('substitutions', {}).get(chord, chord)))
        for k, ch in enumerate(pattern):
            if ch != '.':
                song.strokes.append((t0 + k * slot, 'M' if ch == 'm' else ch.upper(), ch in 'du'))
    song.chords = [chords[0]] + [b for a, b in zip(chords, chords[1:]) if b[1] != a[1]]

    lead = (META['y0'] - META['top']) / ((META['y1'] - META['y0']) / META['sweep_s'])
    done = lambda t, kind: t + (META['mute_hold_s'] + .025 if kind == 'M' else META['sweep_s'] + lead)
    song.switches = [(0., song.chords[0][1])]
    for t_c, chord in song.chords[1:]:
        before = [done(t, k) for t, k, _ in song.strokes if t < t_c - 1e-9]
        song.switches.append((max(before) if before else t_c, chord))

    frets = {n: c['frets'] for n, c in load_table()['chords'].items()}
    for t, kind, _ in song.strokes:
        if kind == 'M':
            continue
        f = frets[song.chord_at(t)]
        for i, s in enumerate(STRING_NAMES):
            share = META['shares'][i] if kind == 'D' else 1. - META['shares'][i]
            song.expected.append({'string': s, 'pitch': OPEN_MIDI[i] + f[i], 'direction': kind,
                                  'onset_s': t + META['sweep_s'] * share})
    song.end_s = song.strokes[-1][0] + TAIL
    return song
