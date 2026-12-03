# Results by level

Made by `scripts/rl_morning.py`. Predictions: [experiment-plan-v3.md](experiment-plan-v3.md).

## Level 1: new changes between practised chords (fretting)

| setup | train sound | dev sound | held-out sound | dev vs v2 | held-out vs v2 |
|---|---|---|---|---|---|
| v2 | 40.6% ± 8.5 [37.4, 44.1] | 44.9% ± 12.3 [35.5, 54.4] | 40.9% ± 10.1 [32.1, 50.4] |  |  |
| v3-assign | 62.2% ± 5.0 [59.1, 65.5] | 69.2% ± 5.1 [60.6, 76.7] | 63.7% ± 4.8 [54.8, 72.6] | +24.3 [+19.3, +29.2] | +22.8 [+18.4, +27.2] |
| v3-assign+posture | 72.7% ± 1.2 [70.1, 75.2] | 77.3% ± 0.5 [70.7, 83.2] | 73.8% ± 3.3 [66.7, 80.6] | +32.4 [+26.6, +38.0] | +33.0 [+27.5, +38.6] |
| v3-assign-cont | n/a | 72.6% ± 0.5 [65.1, 79.2] | n/a | +27.6 [+22.7, +32.5] | n/a |
| v3-long | 47.7% ± 11.7 [44.6, 51.1] | 53.5% ± 16.6 [44.6, 62.4] | n/a | +8.6 [+6.1, +11.3] | n/a |
| v3-posture | 54.4% ± 3.7 [51.5, 57.6] | 61.4% ± 5.1 [53.1, 69.2] | n/a | +16.5 [+13.6, +19.5] | n/a |
| v3-residual | 100.0% ± 0.0 [100.0, 100.0] | 99.6% ± 0.6 [99.0, 100.0] | 100.0% ± 0.0 [100.0, 100.0] | +54.7 [+45.1, +64.0] | +59.1 [+49.6, +67.9] |
| v3-shift | 40.5% ± 3.9 [37.4, 43.9] | 45.4% ± 8.0 [35.9, 54.9] | n/a | +0.5 [-3.6, +4.6] | n/a |
| v3-touch | 44.4% ± 9.6 [41.2, 47.9] | 51.9% ± 10.3 [42.3, 60.8] | n/a | +6.9 [+3.4, +10.5] | n/a |
| v3-touch+shift | 37.4% ± 3.9 [34.4, 40.9] | 42.6% ± 4.1 [33.3, 51.8] | n/a | -2.4 [-5.9, +1.3] | n/a |

Sound: the sound rule, share of rollouts. "vs v2": paired difference in points over the same changes.

**dev, by arm move:**

| setup | no arm move | arm moves | ready ≤ 221 ms |
|---|---|---|---|
| v2 | 70.5% ± 13.7 | 31.2% ± 12.9 | 25.2% ± 3.0 |
| v3-assign | 90.1% ± 2.8 | 58.1% ± 6.5 | 33.1% ± 4.0 |
| v3-assign+posture | 95.0% ± 1.4 | 67.9% ± 1.5 | 39.2% ± 2.8 |
| v3-assign-cont | 91.5% ± 0.8 | 62.4% ± 1.1 | 35.9% ± 3.2 |
| v3-long | 75.5% ± 14.4 | 41.7% ± 18.1 | 29.2% ± 8.7 |
| v3-posture | 83.4% ± 5.2 | 49.6% ± 5.8 | 29.9% ± 5.4 |
| v3-residual | 100.0% ± 0.0 | 99.4% ± 0.9 | 95.7% ± 1.9 |
| v3-shift | 67.6% ± 9.0 | 33.6% ± 7.7 | 25.8% ± 3.0 |
| v3-touch | 74.3% ± 7.0 | 39.9% ± 12.5 | 30.2% ± 17.0 |
| v3-touch+shift | 64.9% ± 11.7 | 30.6% ± 4.3 | 23.6% ± 7.3 |

**heldout, by arm move:**

| setup | no arm move | arm moves | ready ≤ 221 ms |
|---|---|---|---|
| v2 | 52.3% ± 16.7 | 34.8% ± 7.1 | 23.1% ± 3.5 |
| v3-assign | 74.8% ± 4.8 | 57.8% ± 4.9 | 30.7% ± 4.4 |
| v3-assign+posture | 79.0% ± 0.5 | 71.1% ± 5.3 | 37.8% ± 2.8 |
| v3-residual | 100.0% ± 0.0 | 100.0% ± 0.0 | 97.7% ± 0.9 |

## Level 2: chords never practised (Em7, Csus4, G, Dm)

| changes | v3-full (saw them) | trained without them | difference |
|---|---|---|---|
| every chordout change | 79.7% ± 1.4 [75.8, 83.5] | 57.9% ± 3.7 [53.3, 62.7] | -21.8 [-26.0, -17.8] |
| into Em7 | 100.0% ± 0.0 [100.0, 100.0] | 85.2% ± 24.1 [83.7, 86.7] | -14.8 [-16.3, -13.3] |
| out of Em7 | 72.0% ± 1.0 [59.7, 83.7] | 64.2% ± 6.7 [50.5, 77.3] | -7.8 [-16.7, -0.5] |
| into Csus4 | 100.0% ± 0.0 [100.0, 100.0] | 83.5% ± 5.0 [81.2, 85.8] | -16.5 [-18.8, -14.2] |
| out of Csus4 | 72.0% ± 2.3 [60.0, 83.2] | 64.0% ± 6.2 [51.7, 75.8] | -8.0 [-17.1, -0.7] |
| into G | 99.8% ± 0.1 [99.7, 99.9] | 11.1% ± 15.8 [10.1, 12.2] | -88.7 [-89.7, -87.6] |
| out of G | 72.1% ± 1.1 [59.7, 83.2] | 67.5% ± 6.7 [55.2, 78.7] | -4.6 [-9.5, +0.1] |
| into Dm | 49.7% ± 9.7 [48.4, 51.0] | 16.3% ± 17.8 [15.0, 17.7] | -33.4 [-35.4, -31.2] |
| out of Dm | 75.2% ± 0.9 [63.6, 86.1] | 66.4% ± 6.0 [54.6, 77.6] | -8.8 [-17.9, -1.9] |

Prediction (each of the 4 chords within 15 points of v3-full, changes into it): **failed**

## Level 3: change × told deadline (fretting)

| told deadline | parent v3-assign | control (+1000 it.) | v3-assign+timing | timing − parent | timing − control |
|---|---|---|---|---|---|
| 114 ms | 24.7% ± 4.8 | 29.4% ± 1.9 | 26.1% ± 3.4 | +1.4 [-1.2, +4.1] | -3.4 [-6.5, -0.5] |
| 114 ms, arm moves | 13.3% ± 5.1 | 15.6% ± 2.5 | 13.1% ± 1.4 |  |  |
| 144 ms | 30.0% ± 4.2 | 33.5% ± 2.4 | 32.1% ± 6.1 | +2.1 [+0.3, +4.0] | -1.4 [-4.1, +1.0] |
| 177 ms | 31.5% ± 4.4 | 34.6% ± 2.9 | 33.6% ± 6.4 | +2.1 [+0.4, +3.8] | -1.0 [-3.4, +1.2] |
| 221 ms | 33.1% ± 4.0 | 35.9% ± 3.2 | 35.3% ± 6.3 | +2.2 [+0.6, +3.9] | -0.6 [-2.8, +1.4] |
| 260 ms | 33.6% ± 3.9 | 36.6% ± 3.1 | 35.6% ± 6.1 | +2.1 [+0.6, +3.7] | -0.9 [-2.9, +0.9] |
| 435 ms | 35.0% ± 4.0 | 38.1% ± 3.0 | 36.8% ± 6.4 | +1.8 [+0.5, +3.2] | -1.3 [-3.1, +0.4] |

Ready within the deadline (sound rule), dev. The parent and the control never see a deadline.

- T1 (+10 points over parent and control at 177, 221 and 260 ms): **failed**
- T2 (114 ms, arm-moving changes below 10% for both): **failed**
- T3 (sound within 5 points of the parent): **held** (mean over deadlines +3.6)

## Level 4: strumming (rhythm × tempo)

| variant | split | shift mm | seeds | note F1 | notes hit | mutes | onset error ms |
|---|---|---|---|---|---|---|---|
| strum | dev | none | 3 | 0.002 ± 0.002 | 0.1% ± 0.1 | 0.0% ± 0.0 | 33.259 ± 5.000 |
| strum | train | none | 3 | 0.003 ± 0.003 | 0.1% ± 0.2 | 0.0% ± 0.0 | 35.806 ± 5.436 |
| strum-residual | dev | none | 3 | 0.995 ± 0.001 | 99.9% ± 0.1 | 100.0% ± 0.0 | 4.412 ± 0.255 |
| strum-residual | heldout-pair | none | 3 | 0.998 ± 0.001 | 99.8% ± 0.1 | n/a | 5.349 ± 0.810 |
| strum-residual | heldout-tempo | none | 3 | 0.998 ± 0.000 | 99.9% ± 0.0 | 99.8% ± 0.2 | 5.431 ± 0.717 |
| strum-residual | train | none | 3 | 0.998 ± 0.001 | 99.9% ± 0.1 | 100.0% ± 0.0 | 5.491 ± 0.452 |
| strum-residual | train | 0 -2 0 | 3 | 0.992 ± 0.002 | 99.7% ± 0.2 | 5.2% ± 9.0 | 6.057 ± 0.628 |
| strum-residual | train | 0 0 -1 | 3 | 0.918 ± 0.045 | 85.1% ± 7.5 | 80.8% ± 9.3 | 6.147 ± 0.925 |
| strum-residual | train | 0 0 1 | 3 | 0.968 ± 0.006 | 99.9% ± 0.1 | 100.0% ± 0.0 | 9.167 ± 2.245 |
| strum-residual | train | 0 2 0 | 3 | 0.995 ± 0.002 | 99.9% ± 0.1 | 0.3% ± 0.4 | 5.372 ± 0.531 |
| strum-residual-shift | dev | none | 3 | 0.995 ± 0.004 | 99.9% ± 0.1 | 100.0% ± 0.0 | 4.751 ± 0.642 |
| strum-residual-shift | heldout-pair | none | 3 | 0.999 ± 0.001 | 99.9% ± 0.0 | n/a | 4.477 ± 0.161 |
| strum-residual-shift | heldout-tempo | none | 3 | 0.997 ± 0.001 | 99.8% ± 0.1 | 100.0% ± 0.0 | 4.510 ± 0.171 |
| strum-residual-shift | train | none | 3 | 0.999 ± 0.001 | 99.9% ± 0.0 | 100.0% ± 0.0 | 4.472 ± 0.413 |
| strum-residual-shift | train | 0 -2 0 | 3 | 0.994 ± 0.002 | 99.9% ± 0.1 | 93.8% ± 0.3 | 5.076 ± 0.295 |
| strum-residual-shift | train | 0 0 -1 | 3 | 0.993 ± 0.000 | 98.8% ± 0.0 | 100.0% ± 0.0 | 4.609 ± 0.071 |
| strum-residual-shift | train | 0 0 1 | 3 | 0.991 ± 0.003 | 99.9% ± 0.2 | 100.0% ± 0.0 | 6.028 ± 1.088 |
| strum-residual-shift | train | 0 2 0 | 3 | 0.997 ± 0.001 | 100.0% ± 0.0 | 77.4% ± 20.7 | 4.312 ± 0.548 |

- S1 strum (train F1 ≥ 0.95, mutes ≥ 90%, onset ≤ 15 ms): **failed**
- S1 strum-residual (train F1 ≥ 0.95, mutes ≥ 90%, onset ≤ 15 ms): **held**
- S2 strum-residual (heldout-pair vs train): +0.0 F1 points, **held**
- S3 strum-residual (heldout-tempo vs train): +0.0 F1 points (see the tempo split rows)
- S1 strum-residual-shift (train F1 ≥ 0.95, mutes ≥ 90%, onset ≤ 15 ms): **held**
- S2 strum-residual-shift (heldout-pair vs train): +0.0 F1 points, **held**
- S3 strum-residual-shift (heldout-tempo vs train): -0.1 F1 points (see the tempo split rows)
- S5 (strum from scratch reaches train F1 ≥ 0.5): **failed**

## Level 5: songs (first 8 bars; scripted strummer unless named)

| song | bars | fretting | strumming | seeds | song F1 | chord at stroke | rhythm F1 | changes on cue |
|---|---|---|---|---|---|---|---|---|
| riptide | 8 | v2 | scripted | 3 | 0.880 [0.814, 0.918] | 0.635 [0.522, 0.697] | 0.999 [0.999, 1.000] | 0.446 [0.388, 0.512] |
| riptide | 8 | v3-assign | scripted | 3 | 0.914 [0.900, 0.931] | 0.758 [0.714, 0.825] | 0.974 [0.974, 0.975] | 0.696 [0.537, 0.787] |
| riptide | 8 | v3-assign | strum-residual | 3 | 0.927 [0.906, 0.955] | 0.755 [0.720, 0.822] | 0.990 [0.979, 0.999] | 0.700 [0.537, 0.787] |
| riptide | 8 | v3-assign+timing | scripted | 3 | 0.879 [0.836, 0.918] | 0.743 [0.686, 0.816] | 0.974 [0.974, 0.975] | 0.529 [0.412, 0.738] |
| riptide | 8 | v3-assign-cont | scripted | 3 | 0.908 [0.878, 0.927] | 0.776 [0.700, 0.827] | 0.973 [0.973, 0.973] | 0.679 [0.525, 0.925] |
| riptide | 8 | v3-residual | scripted | 3 | 0.974 [0.973, 0.974] | 1.000 [1.000, 1.000] | 0.974 [0.973, 0.974] | 1.000 [1.000, 1.000] |
| riptide | 8 | v3-residual | strum-residual | 3 | 0.989 [0.978, 0.999] | 1.000 [1.000, 1.000] | 0.989 [0.978, 0.999] | 1.000 [1.000, 1.000] |
| riptide | 8 | v3-residual | strum-residual-shift | 3 | 0.972 [0.947, 0.986] | 0.999 [0.998, 1.000] | 0.972 [0.947, 0.986] | 1.000 [1.000, 1.000] |
| viva-la-vida | 8 | v2 | scripted | 3 | 0.665 [0.598, 0.702] | 0.434 [0.218, 0.580] | 0.900 [0.900, 0.901] | 0.336 [0.179, 0.417] |
| viva-la-vida | 8 | v3-assign | scripted | 3 | 0.883 [0.856, 0.907] | 0.785 [0.719, 0.846] | 0.947 [0.946, 0.947] | 0.751 [0.688, 0.825] |
| viva-la-vida | 8 | v3-assign | strum-residual | 3 | 0.914 [0.874, 0.937] | 0.782 [0.702, 0.861] | 0.980 [0.972, 0.993] | 0.754 [0.679, 0.871] |
| viva-la-vida | 8 | v3-assign+timing | scripted | 3 | 0.914 [0.896, 0.934] | 0.879 [0.818, 0.945] | 0.947 [0.947, 0.948] | 0.771 [0.675, 0.858] |
| viva-la-vida | 8 | v3-assign-cont | scripted | 3 | 0.902 [0.854, 0.933] | 0.857 [0.739, 0.957] | 0.947 [0.947, 0.948] | 0.708 [0.667, 0.742] |
| viva-la-vida | 8 | v3-residual | scripted | 3 | 0.946 [0.944, 0.947] | 0.994 [0.987, 1.000] | 0.947 [0.947, 0.947] | 0.961 [0.900, 1.000] |
| viva-la-vida | 8 | v3-residual | strum-residual | 3 | 0.978 [0.969, 0.989] | 0.995 [0.988, 1.000] | 0.979 [0.971, 0.992] | 0.961 [0.900, 1.000] |
| viva-la-vida | 8 | v3-residual | strum-residual-shift | 3 | 0.934 [0.901, 0.975] | 0.995 [0.987, 1.000] | 0.936 [0.905, 0.976] | 0.963 [0.900, 1.000] |
| fly-me-to-the-moon | 8 | v2 | scripted | 3 | 0.654 [0.646, 0.661] | 0.236 [0.176, 0.273] | 0.983 [0.983, 0.984] | 0.172 [0.156, 0.203] |
| fly-me-to-the-moon | 8 | v3-assign | scripted | 3 | 0.886 [0.882, 0.890] | 0.633 [0.629, 0.635] | 0.992 [0.992, 0.992] | 0.622 [0.555, 0.664] |
| fly-me-to-the-moon | 8 | v3-assign | strum-residual | 3 | 0.880 [0.875, 0.882] | 0.626 [0.621, 0.629] | 0.988 [0.981, 0.992] | 0.594 [0.523, 0.648] |
| fly-me-to-the-moon | 8 | v3-assign+timing | scripted | 3 | 0.869 [0.841, 0.897] | 0.631 [0.565, 0.668] | 0.992 [0.991, 0.992] | 0.576 [0.547, 0.594] |
| fly-me-to-the-moon | 8 | v3-assign-cont | scripted | 3 | 0.863 [0.838, 0.896] | 0.599 [0.559, 0.658] | 0.992 [0.991, 0.992] | 0.562 [0.516, 0.641] |
| fly-me-to-the-moon | 8 | v3-residual | scripted | 3 | 0.987 [0.979, 0.992] | 0.985 [0.965, 1.000] | 0.991 [0.991, 0.992] | 0.979 [0.953, 1.000] |
| fly-me-to-the-moon | 8 | v3-residual | strum-residual | 3 | 0.983 [0.978, 0.990] | 0.986 [0.966, 1.000] | 0.988 [0.981, 0.992] | 0.974 [0.945, 1.000] |
| fly-me-to-the-moon | 8 | v3-residual | strum-residual-shift | 3 | 0.961 [0.948, 0.969] | 0.987 [0.969, 1.000] | 0.966 [0.950, 0.979] | 0.982 [0.953, 1.000] |
| stand-by-me | 8 | v2 | scripted | 3 | 0.565 [0.525, 0.607] | 0.111 [0.051, 0.168] | 0.934 [0.933, 0.934] | 0.198 [0.047, 0.297] |
| stand-by-me | 8 | v3-assign | scripted | 3 | 0.780 [0.736, 0.837] | 0.570 [0.465, 0.691] | 0.934 [0.934, 0.935] | 0.552 [0.469, 0.719] |
| stand-by-me | 8 | v3-assign | strum-residual | 3 | 0.808 [0.776, 0.843] | 0.573 [0.500, 0.688] | 0.971 [0.945, 0.994] | 0.583 [0.500, 0.688] |
| stand-by-me | 8 | v3-assign+timing | scripted | 3 | 0.830 [0.772, 0.871] | 0.643 [0.453, 0.758] | 0.934 [0.933, 0.934] | 0.750 [0.484, 0.922] |
| stand-by-me | 8 | v3-assign-cont | scripted | 3 | 0.793 [0.718, 0.865] | 0.577 [0.414, 0.742] | 0.934 [0.933, 0.934] | 0.693 [0.422, 0.938] |
| stand-by-me | 8 | v3-residual | scripted | 3 | 0.868 [0.737, 0.934] | 0.859 [0.578, 1.000] | 0.935 [0.934, 0.936] | 0.995 [0.984, 1.000] |
| stand-by-me | 8 | v3-residual | strum-residual | 3 | 0.901 [0.784, 0.974] | 0.862 [0.586, 1.000] | 0.971 [0.945, 0.995] | 0.995 [0.984, 1.000] |
| stand-by-me | 8 | v3-residual | strum-residual-shift | 3 | 0.831 [0.669, 0.965] | 0.863 [0.590, 1.000] | 0.896 [0.860, 0.965] | 1.000 [1.000, 1.000] |

Mean over seeds [lowest, highest seed]. Scripted song player on the same 8 bars: Riptide 1.000, Viva la Vida 0.983, Fly Me to the Moon 0.948, Stand By Me 0.953 (song F1).

## Hidden shift (exploratory), dev sound

| setup | none | 0 -1 0 mm | 0 -2 0 mm | 0 -4 0 mm | 0 -6 0 mm | 0 0 -1 mm | 0 0 1 mm | 0 1 0 mm | 0 2 0 mm | 0 4 0 mm | 0 6 0 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v2 | 44.9% ± 12.3 | 44.5% ± 9.2 | 40.8% ± 7.4 | 24.3% ± 6.2 | 15.6% ± 1.9 | 44.4% ± 12.0 | 45.4% ± 12.4 | 46.8% ± 14.4 | 47.9% ± 11.4 | 47.3% ± 9.9 | 41.1% ± 7.1 |
| v3-touch | 51.9% ± 10.3 | 47.5% ± 9.3 | 38.9% ± 8.9 | 20.5% ± 2.8 | 9.4% ± 3.7 | 50.9% ± 10.8 | 52.7% ± 10.3 | 54.4% ± 10.6 | 57.4% ± 11.2 | 56.8% ± 9.3 | 53.0% ± 0.4 |
| v3-shift | 45.4% ± 8.0 | 44.4% ± 8.5 | 43.1% ± 8.3 | 35.7% ± 7.1 | 23.7% ± 5.1 | 45.0% ± 8.1 | 46.5% ± 8.4 | 46.5% ± 7.9 | 47.0% ± 7.6 | 47.9% ± 6.2 | 47.0% ± 7.2 |
| v3-touch+shift | 42.6% ± 4.1 | 41.8% ± 2.6 | 42.0% ± 2.8 | 36.5% ± 5.5 | 21.2% ± 7.6 | 42.2% ± 4.2 | 42.3% ± 4.8 | 42.9% ± 4.7 | 44.2% ± 3.2 | 44.9% ± 1.6 | 44.6% ± 0.2 |

Shift "x y z" in mm: y across the strings, z off the fretboard.
