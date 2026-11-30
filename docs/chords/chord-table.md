# Frozen chord table (frozen 2026-11-23; measures updated 2026-11-29)

Every chord below was calibrated with physics in the human-like grip with real gravity, on the Shadow Hand with **soft fingertip pad A** on every fingertip (sinks about 0.4–0.7 mm when pressing, closer to a human fingertip, which sinks 1–3 mm; `experiments/hand_pose/soft_pad.py`). One hand model for the whole table, because a policy is trained on one hand.

**Success: the sound rule** (`experiments/hand_pose/sound_rule.py`): during the 60 s hold, every string sounds its target note (pressed at the right fret with at least 0.01 N in total, nothing of the hand touching it between that fret and the bridge) for at least 95% of the time. **Measures reported beside it** (user, 2026-11-29; `docs/risks.md`, entry 6):

- **Clean hold / clean approach:** share of the hold, and of the way in (calibration's kept trial), with unwanted contact of 0.01 N or more: anything other than the allowed note contacts (finger on finger, palm, another string, the neck outside the finger's fret). 0% on both is what the old strict rule required.
- **Weakest press:** the mean pressing force on the chord's most lightly pressed string, and as a share of 1 N, the low end of what a real nylon string needs (force margin). Our strings are rigid, so this shows how far the simulation is from real pressing, not whether the note sounds.
- **Ready margin** (how early a chord is ready before the next strum) belongs to chord changes: `experiments/hand_pose/song_player.py`.

**In the table: 28 chords** (sound rule); 28 of them clean on the way in and while holding. Weakest press across the table: 0.02–0.15 N (force margin 2–15% of 1 N). Calibration folder: `outputs/holds-final` (scenes and scores in Git since 2026-11-29; made by `experiments/hand_pose/freeze_table.py`). Chart with diagrams: [chord-chart.md](chord-chart.md).

## Open-position chords

| Chord | Frets (G C E A) | Fingers | Sounds right | Unwanted contact: hold / way in | Weakest press (force margin) | Why not |
|---|---|---|---|---|---|---|
| A | 2 1 0 0 | middle G2, index C1 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| A7 | 0 1 0 0 | index C1 | **yes** | 0% / 0% | 0.11 N (11% of 1 N) |  |
| Am | 2 0 0 0 | middle G2 | **yes** | 0% / 0% | 0.10 N (10% of 1 N) |  |
| Am7 | 0 0 0 0 | all open | **yes** | 0% / 0% | no pressed string |  |
| Amaj7 | 1 1 0 0 | middle G1, index C1 | **yes** | 0% / 0% | 0.10 N (10% of 1 N) |  |
| C | 0 0 0 3 | ring A3 | **yes** | 0% / 0% | 0.15 N (15% of 1 N) |  |
| C#m | 1 1 0 4 | middle G1, index C1, little A4 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| C7 | 0 0 0 1 | index A1 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| Caug | 1 0 0 3 | index G1, ring A3 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| Cmaj7 | 0 0 0 2 | middle A2 | **yes** | 0% / 0% | 0.13 N (13% of 1 N) |  |
| Csus4 | 0 0 1 3 | index E1, ring A3 | **yes** | 0% / 0% | 0.12 N (12% of 1 N) |  |
| D | 2 2 2 0 | index G2, middle C2, ring E2 | no | 100% / 36% | 0.00 N (0% of 1 N) | G: open; E: fret 3 (rfdistal) |
| D7 | 2 0 2 0 | index G2, middle E2 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| Dm | 2 2 1 0 | middle G2, ring C2, index E1 | **yes** | 0% / 0% | 0.07 N (7% of 1 N) |  |
| Dm7 | 2 2 1 3 | index E1, middle G2, ring C2, little A3 | **yes** | 0% / 0% | 0.07 N (7% of 1 N) |  |
| Dsus2 | 2 2 0 0 | middle G2, ring C2 | **yes** | 0% / 0% | 0.08 N (8% of 1 N) |  |
| E | 1 4 0 2 | index G1, middle A2, little C4 | **yes** | 0% / 0% | 0.08 N (8% of 1 N) |  |
| E7 | 1 2 0 2 | index G1, middle C2, ring A2 | **yes** | 0% / 0% | 0.05 N (5% of 1 N) |  |
| Eb | 0 3 3 1 | index A1, ring C3, little E3 | no | 100% / 0% | 0.00 N (0% of 1 N) | E: fret 4 (lfdistal) |
| Em | 0 4 3 2 | index A2, middle E3, ring C4 | **yes** | 0% / 0% | 0.15 N (15% of 1 N) |  |
| Em7 | 0 2 0 2 | index C2, middle A2 | **yes** | 0% / 0% | 0.12 N (12% of 1 N) |  |
| F | 2 0 1 0 | middle G2, index E1 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| F#m | 2 1 2 0 | middle G2, index C1, ring E2 | **yes** | 0% / 0% | 0.07 N (7% of 1 N) |  |
| Fm | 1 0 1 3 | index G1, middle E1, little A3 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| Fmaj7 | 2 4 1 0 | index E1, middle G2, little C4 | **yes** | 0% / 0% | 0.07 N (7% of 1 N) |  |
| G | 0 2 3 2 | index C2, ring E3, middle A2 | **yes** | 0% / 0% | 0.11 N (11% of 1 N) |  |
| G7 | 0 2 1 2 | middle C2, index E1, ring A2 | **yes** | 0% / 0% | 0.07 N (7% of 1 N) |  |
| Gm | 0 2 3 1 | index A1, middle C2, ring E3 | **yes** | 0% / 0% | 0.09 N (9% of 1 N) |  |
| Gsus2 | 0 2 3 0 | index C2, ring E3 | **yes** | 0% / 0% | 0.11 N (11% of 1 N) |  |

## Barre chords and barre variants

| Chord | Frets (G C E A) | Fingers | Sounds right | Unwanted contact: hold / way in | Weakest press (force margin) | Why not |
|---|---|---|---|---|---|---|
| B | 4 3 2 2 | index barre EA2, middle C3, ring G4 | no | 100% / 81% | 0.00 N (0% of 1 N) | G: fret 2 (ffdistal), open; C: fret 4 (rfdistal); E: open, fret 3 (mfdistal); A: open |
| B7 | 2 3 2 2 | index barre GEA2, middle C3 | no | 100% / 43% | 0.00 N (0% of 1 N) | G: open; E: open; A: open |
| Bb | 3 2 1 1 | index barre EA1, middle C2, ring G3 | no | 100% / 100% | 0.00 N (0% of 1 N) | G: fret 4 (rfdistal), open; E: open; A: open |
| Bbm | 3 1 1 1 | index barre CEA1, ring G3 | no | 100% / 100% | 0.00 N (0% of 1 N) | G: fret 4 (rfdistal), open; C: open; E: open; A: open |
| Bm | 4 2 2 2 | index barre CEA2, ring G4 | no | 100% / 20% | 0.00 N (0% of 1 N) | G: muted by rfdistal; C: fret 4 (rfdistal); E: open; A: open |
| Bm7 | 2 2 2 2 | index barre GCEA2 | no | 0% / 19% | 0.00 N (0% of 1 N) | G: open; C: open; E: open |
| Cm | 0 3 3 3 | index barre CEA3 | no | 100% / 46% | 0.00 N (0% of 1 N) | C: open; E: open; A: open |
| Cm_ring | 0 3 3 3 | ring barre CEA3 | no | 0% / 0% | 0.00 N (0% of 1 N) | C: open; E: open |
| Dbarre | 2 2 2 0 | index barre GCE2 | no | 100% / 100% | 0.00 N (0% of 1 N) | G: open; E: open |
| Dm7barre | 2 2 1 3 | middle barre GC2, index E1, ring A3 | no | 100% / 27% | 0.00 N (0% of 1 N) | G: open; C: open |
| Dsus2barre | 2 2 0 0 | index barre GC2 | **yes** | 0% / 0% | 0.02 N (2% of 1 N) |  |
| Ebarre | 4 4 4 2 | index A2, ring barre GCE4 | no | 100% / 38% | 0.00 N (0% of 1 N) | G: open; C: open; E: open |
| Ebbarre | 0 3 3 1 | index A1, ring barre CE3 | no | 100% / 31% | 0.00 N (0% of 1 N) | C: open; E: open |
| Gm7 | 0 2 1 1 | index barre EA1, middle C2 | no | 100% / 26% | 0.00 N (0% of 1 N) | E: open; A: open |
| Gmaj7 | 0 2 2 2 | index barre CEA2 | no | 0% / 0% | 0.00 N (0% of 1 N) | C: open |
