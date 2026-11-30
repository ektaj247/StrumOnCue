"""Sound from the notes the simulation detected (step 2: "sound from the detected notes").

The strings in the simulation are rigid and silent; the note detector (strum/strumming.py) reports, for every string
the strumming hand crosses, the pitch it would sound (from the fretting hand's contacts) and the time. This file turns
those events into audio with the Karplus-Strong plucked-string method (a burst of noise fed through a delay line one
period long with a gentle low-pass in the loop: it rings at the string's pitch and decays like a plucked nylon string).

  * Every detected note starts a pluck at its onset, at its pitch.
  * A note stops (10 ms fade) when the same string is struck again or muted (Stand By Me's chunks).
  * Loudness: every stroke is equally loud, upstrokes at 0.8 (players' upstrokes are lighter); contact force is not
    used yet (the strumming hand does not touch the strings in the simulation). The mute itself adds a short
    percussive click, as a chunk does.

    synth(notes, mutes, duration) -> float32 mono audio at RATE
    write_wav(path, audio)
    mux(video_path, wav_path, out_path)      video with sound, with the ffmpeg that imageio ships
"""
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

RATE = 44100
DECAY = .996            # loop gain per period: nylon strings ring for about 1-2 s
UP_GAIN = .8
FADE_S = .01


def pluck(freq, seconds, rng, brightness=.5):
    period = RATE / freq
    n = max(2, int(round(period - .5)))          # the two-point average in the loop adds half a sample of delay
    length = int(seconds * RATE)
    burst = np.zeros(length)
    k = min(n, length)
    burst[:k] = lfilter([1 - brightness], [1, -brightness], rng.uniform(-1, 1, k))   # softened noise (finger, not pick)
    a = np.zeros(n + 2)                           # y[t] = x[t] + DECAY * (y[t-n] + y[t-n-1]) / 2
    a[0] = 1.
    a[n] = a[n + 1] = -DECAY / 2
    return lfilter([1.], a, burst)


def synth(notes, mutes, duration, seed=0):
    rng = np.random.default_rng(seed)
    out = np.zeros(int((duration + 2.) * RATE))
    by_string = {}
    for note in sorted(notes, key=lambda e: e['onset_s']):
        by_string.setdefault(note['string'], []).append(note)
    for string, items in by_string.items():
        for k, note in enumerate(items):
            start = note['onset_s']
            stops = [x['onset_s'] for x in items[k + 1:k + 2]] + [m for m in mutes if m > start]
            stop = min(stops) if stops else duration + 2.
            seconds = stop - start
            freq = 440. * 2 ** ((note['pitch'] - 69) / 12)
            wave_ = pluck(freq, min(seconds + FADE_S, 3.), rng)
            if seconds < 3.:
                f = int(FADE_S * RATE)
                end = min(len(wave_), int(seconds * RATE) + f)
                wave_ = wave_[:end]
                wave_[-f:] *= np.linspace(1, 0, min(f, len(wave_)))
            gain = UP_GAIN if note['direction'] == 'U' else 1.
            i = int(start * RATE)
            out[i:i + len(wave_)] += gain * wave_[:len(out) - i]
    for m in mutes:                                 # the chunk: a short muffled thump
        i = int(m * RATE)
        n = int(.03 * RATE)
        click = lfilter([.15], [1, -.9], rng.uniform(-1, 1, n)) * np.linspace(1, 0, n) ** 2
        out[i:i + n] += click[:len(out) - i]
    peak = np.abs(out).max()
    return (out / peak * .8 if peak > 0 else out).astype(np.float32)


def write_wav(path, audio):
    data = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(data.tobytes())
    return Path(path)


def mux(video, audio, out):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', str(video), '-i', str(audio),
           # CRF 26: about 4x smaller than the raw recording with no visible loss, small enough to share in Git
           '-c:v', 'libx264', '-crf', '26', '-preset', 'slow', '-c:a', 'aac', '-b:a', '192k', '-shortest', str(out)]
    subprocess.run(cmd, check=True)
    return Path(out)
