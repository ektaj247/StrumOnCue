# Viva la Vida (Coldplay): strum chart

![strum chart](viva-la-vida-strum.svg)

Pattern `d.d.d.dd.d.dd.d.` on repeat at 138 BPM. Each slot is an eighth note (0.217 s); one cycle is 16 slots (two bars of 4/4, 3.48 s) and holds two chords. 9 downstrokes per cycle, no upstrokes.

| Slot | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Count | 1 | & | 2 | & | 3 | & | 4 | & | 1 | & | 2 | & | 3 | & | 4 | & |
| Strum | d | · | d | · | d | · | d | d | · | d | · | d | d | · | d | · |
| Cycle 1 | **C** | – | – | – | – | – | – | **Dsus2** | – | – | – | – | – | – | – | – |
| Cycle 2 | **G** | – | – | – | – | – | – | **Em** | – | – | – | – | – | – | – | – |

Intro, verses, interludes and outro: the C D G Em loop on repeat. Not in the demo: the chorus ending C D Bm Em (Bm fails).

D is played as Dsus2 (2 2 0 0): D fails physics on this hand; Dsus2 is a common substitute and passes.

**Time for each chord change** (from the last strum of one chord to the first strum of the next):

| Change | Last strum | Next strum | Time to change |
|---|---|---|---|
| C → Dsus2 | slot 7 | slot 8 | 1 slot = 0.22 s |
| Dsus2 → G | slot 15 | slot 1 | 2 slots = 0.43 s |
| G → Em | slot 7 | slot 8 | 1 slot = 0.22 s |
| Em → C | slot 15 | slot 1 | 2 slots = 0.43 s |

**What this asks of the hands.** The change in the middle of each cycle gets one slot (0.22 s): the next chord must be pressed 217 ms after the previous strum, the tightest deadline in our songs (the robot's "on cue" test). Every downstroke is followed by a silent return to the top of the strings (the hand passes above them, as a player's missed upstroke); after slots 7 and 12 the next downstroke comes one slot later, so that return takes 217 ms. Neither has been tested yet: the strummer plays three strokes per chord at 70 BPM today.

Pattern and chord timing: our own reading (2026-11-23). Chords: Ultimate Guitar ukulele chart 1383292 (capo 1 on the record; no capo modelled, so it sounds a semitone low). Tempo: 138 BPM (Ultimate Guitar, Hooktheory).
