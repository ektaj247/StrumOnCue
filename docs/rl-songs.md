# Both hands in one scene (compositional level 5)

[strum/rl_song/](../strum/rl_song/) puts the fretting hand and the strumming hand, each the entity of its own task, on one ukulele, and [scripts/rl_song.py](../scripts/rl_song.py) plays a song with each hand either a trained policy (checkpoint) or its scripted stand-in.

| Part | Design |
|---|---|
| Physics | 2 ms, as strumming needs. Strumming acts every 10 ms and fretting every 20 ms, as each was trained; the fretting action is held in between |
| Observations | Each policy gets exactly what it was trained with, as its own observation group |
| Conductor | The song file (`manifests/songs/`) as the scripted song player reads it: timed strokes for the strumming hand; the fretting target switches to the next chord as soon as the last stroke on the old one is over |
| Pitch | Each detected note takes the fret its string sounds at that instant under the sound rule, from the fretting hand's contacts only |
| Scripted stand-ins | Fretting: the target chord's calibrated command every 20 ms (no planned move). Strumming: the scripted contact strummer through the strumming actions |

**Scores**, per rollout: rhythm F1 (string, direction and time, pitch ignored: the strumming hand), chord at stroke (share of strokes during which the target chord sounds right: the fretting hand), song F1 (string, pitch, direction and time: both), and the ready margin of each chord change.

## The fretting policy at 2 ms

v2 seed 42, the 66 dev changes, 32 rollouts each, same settings (`rl_eval.py --physics-dt 0.002`):

| | 4 ms (trained) | 2 ms | Paired difference [95% interval] |
|---|---:|---:|---|
| Sound rule held | 50.0% | 51.1% | +1.2 points [+0.1, +2.3] |
| Strict held | 43.6% | 43.3% | −0.3 [−1.3, +0.7] |
| Clean | 8.6% | 7.2% | −1.4 [−2.9, −0.2] |

No change moves by more than 25 points. The calibrated holds stay 100% correct at 2 ms (`rl_selfcheck.py --physics-dt 0.002`); the chord scenes were calibrated at 2 ms.

## First results (2026-12-02)

First 8 bars of each song. Learned fretting (v2, seeds 42, 1, 2) with the scripted strummer, 16 rollouts per seed; scripted song player on the same bars as the baseline.

| Song | BPM | Scripted player F1 (changes on cue) | Song F1, v2 [seed range] | Rhythm F1 | Chord at stroke | Changes on cue |
|---|---:|---|---|---:|---:|---:|
| Riptide | 160 | 1.000 (5/5) | 0.880 [0.814, 0.918] | 0.999 | 0.64 | 45% |
| Viva la Vida | 138 | 0.983 (11/15) | 0.665 [0.598, 0.702] | 0.900 | 0.43 | 34% |
| Fly Me to the Moon | 120 | 0.948 (3/8) | 0.654 [0.646, 0.661] | 0.983 | 0.24 | 17% |
| Stand By Me | 118 | 0.953 (1/4) | 0.565 [0.525, 0.607] | 0.934 | 0.11 | 20% |

The fretting policy never trained with a strumming hand, at 2 ms or on song timing. Where song F1 drops while rhythm stays high, the chord is not sounding right when the stroke arrives: the fretting hand. With both hands scripted, Viva la Vida and Stand By Me score rhythm 0.95 and 0.93, not 1.0: the strumming hand's finger drift in long episodes ([rl-strumming.md](rl-strumming.md)). Score excerpts of about 8 s until the strumming scene couples J1 and J2.

The scripted fretting stand-in jumps straight to each calibrated command and misses Riptide's 128 ms windows (0/2 changes on cue, chord at stroke 95%, song F1 0.96 over 4 bars); the scripted song player, which plans the move, is the baseline.

## v3 fretting and both hands learned (2026-12-03)

First 8 bars, 3 seeds, 16 rollouts each; song F1, mean [lowest, highest seed]. Learned strumming = strum-residual (scripted stroke plus learned corrections).

| Fretting + strumming | Riptide | Viva la Vida | Fly Me to the Moon | Stand By Me |
|---|---|---|---|---|
| v2 + scripted | 0.880 | 0.665 | 0.654 | 0.565 |
| v3-residual + scripted | 0.974 | 0.946 | 0.990 | 0.867 |
| v3-assign + learned | 0.927 [0.906, 0.955] | 0.914 [0.874, 0.937] | 0.880 [0.875, 0.882] | 0.808 [0.776, 0.843] |
| **v3-residual + learned** | **0.989** [0.978, 0.999] | **0.978** [0.969, 0.989] | **0.983** [0.978, 0.990] | **0.901** [0.784, 0.974] |
| v3-residual + learned (trained on shifts) | 0.972 | 0.934 | 0.961 | 0.831 |
| Scripted song player | 1.000 | 0.983 | 0.948 | 0.953 |

Both hands learned and never trained together: song F1 0.90 to 0.99 (mean 0.96), close to the scripted song player. With v3-residual fretting the chord is right at 99–100% of strokes on three songs; on Stand By Me one seed gets it right at only 59%. The purely learned fretting hand (v3-assign, no calibrated pose) with learned strumming: 0.81 to 0.93. The learned strumming hand keeps better rhythm than the script in long songs (rhythm F1 0.97–0.99 against 0.93–0.99). The strummer trained on a moved ukulele is slightly worse on the fixed one.

Level 3 in the songs (each policy told the song's next stroke, scripted strumming, 3 seeds): v3-assign+timing and the v3-assign control score alike.

| Song F1 | Riptide | Viva la Vida | Fly Me to the Moon | Stand By Me |
|---|---:|---:|---:|---:|
| v3-assign+timing | 0.88 | 0.91 | 0.87 | 0.83 |
| v3-assign-cont (control) | 0.91 | 0.90 | 0.86 | 0.79 |

Differences are within 4 points either way, inside the seed spread (up to 0.15 on Stand By Me): knowing the deadline does not help in songs either.

Videos (`rl_song.py --video`, replayed in the scripted player's scene): `outputs/demo-rl/`.

