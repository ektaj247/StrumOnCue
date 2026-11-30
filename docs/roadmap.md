# Roadmap from here

As of 2026-11-23. Demo on December 3. This lists what comes next and in which order. Results so far are in [final_report.md](final_report.md) and the [hand-pose log](../experiments/hand_pose/README.md).

## 1. Finalise the chord list

**Frozen 2026-11-23: 28 chords** ([chords/chord-table.md](chords/chord-table.md)), all with soft fingertip pad A: every open chord except D and Eb, plus barre Dsus2. Judged by the sound rule, with the strict rule as the second score; all 28 pass both. The history below is kept as the record of how the list was reached.

Before freezing the list:

1. **Am7** (0 0 0 0): no pressed strings; check that calibration accepts an empty fingering. Adds changes where every finger lifts.
2. **Retry the failed chords**, using what the contact measurements showed (hand-pose log, step 37):
   - **Dm, Fm:** the finger at the nut-side end of a shared fret lands on the fret-1 wire (Dm) or the nut (Fm). Test a larger nut-side margin (5–6 mm) than bridge-side margin (3 mm). *Done (hand-pose log, steps 39–40): Dm passes physics; Fm sounds all notes but its index base touches the palm.*
   - **D, Dsus2:** the fingers jam before reaching the strings. Test a per-chord forearm roll (twisting the hand across the strings), added like the forearm slide, and the big-hand fingerings from [research/ukulele-technique.md](research/ukulele-technique.md).
3. **Barre chords.** They need new code: one finger assigned to several strings, the middle segment of a finger allowed to press, and a flat-finger target in the planner (roadmap milestone 13, time box about two days). Chosen to test:

| Chord | Frets (G C E A) | Shape | Why |
|---|---|---|---|
| **Gmaj7** | 0 2 2 2 | one finger across C, E, A at fret 2 | Same shape as Cm one fret lower: train one, test the other |
| **Cm** | 0 3 3 3 | one finger across C, E, A at fret 3 | Pair for Gmaj7; with G and C it completes a common four-chord loop |
| **Bb** | 3 2 1 1 | index across E and A at fret 1, middle C2, ring G3 | Partial barre; one of the most common chords in songs |
| **B7** | 2 3 2 2 | index across all four strings at fret 2, middle C3 | Full four-string barre within fret 3 |
| **D (barre form)** | 2 2 2 0 | one finger across G, C, E at fret 2 | The big-hand fix for the failed D |
| Gm7 (optional) | 0 2 1 1 | index across E and A at fret 1, middle C2 | Small partial barre; pairs with Gm |
| **Eb** | 0 3 3 1 | ring finger across C and E at fret 3, index A1 | Moved here from the open chords (the ring finger covers two strings) |

**Fret 4 (requested 2026-11-21).** The songs need Em, Bm and Fmaj7, which use fret 4. Cost: the ukulele model already has 5 frets, so geometry, note detection and the planner handle fret 4 unchanged; the policy's goal input grows from one-hot over frets 0–3 to 0–4 (`MAX_FRET` in `strum/rl/chords.py`, 16 → 20 numbers). This must happen before any training, since it changes the policy's input size. Fret 5 and above stay out of scope.

| Chord | Frets (G C E A) | Type | Why |
|---|---|---|---|
| **Em** | 0 4 3 2 | open, three fingers | Count on Me, Can't Help Falling in Love; minimal pair with Em7 (0 2 0 2) |
| **Fmaj7** | 2 4 1 0 | open, three fingers | Riptide bridge; one finger more than F (2 0 1 0) |
| **E** | 1 4 0 2 | open, three fingers | Very common, notoriously hard on ukulele; pairs with E7 (1 2 0 2) |
| **C#m** | 1 1 0 4 | open, index on G1 and C1 | Widest stretch (frets 1 to 4); Hey, Soul Sister |
| **Bm** | 4 2 2 2 | barre at 2, ring on G4 | Viva la Vida; pairs with B7 (2 3 2 2); tested with the barre chords |
| **E (barre form)** | 4 4 4 2 | barre at 4 | The full-barre E; tested with the barre chords |
| B (from the songs) | 4 3 2 2 | barre at 2, fingers on frets 3 and 4 | Hey, Soul Sister; tested with the barre chords |

C#m and the barre E confirmed by the user (2026-11-21).

Also from the songs: Bm7 (2 2 2 2, simplest full barre) and Dm7 (2 2 1 3, four fingers). Correction: Bbm (3 1 1 1) fits within frets 0–3 and is a partial barre like Bb; it was wrongly listed as needing fret 4.

4. **Freeze** the list and record each chord's fingering and why it was chosen. *Done 2026-11-23, a day early: [chords/chord-table.md](chords/chord-table.md).* **Freeze date: November 24** (approved by the user 2026-11-22); chords that do not pass by then go to future work or a stretch set.

**Decisions of 2026-11-22 (user):** barre chords get their own hand placement (two more forearm slides, across the neck and toward or away from the fretboard, up to 30 mm; `barre_place.py`), with the pressing segments allowed to fall back to the other split; Fm: strict rule with the planner avoiding the palm first, then a force-limited exception, then a palm collision shape fitted to the visible hand, in that order until it passes; E: spread the pressing fingers slightly before landing.

## 2. Choose the held-out chord changes

Before running any new chord change: list all changes among the final chords, describe each by structure (fingers that move, finger kept down, strings that change fret), and split into training, development held-out and final held-out groups with matched controls. Then run the training changes with the scripted player. Held-out changes are run once, after the planner is frozen, as the reference.

## 3. Songs

**Goal:** a few songs played properly, end to end, including verses, choruses and bridge, with changes of progression, tempo and intensity; and a few short showcases (intro to first chorus) for difficult chords.

**When:** after the pieces they depend on, all of which are in the roadmap:

1. **Task compiler** (milestone 2): turns a song (chords, pattern, tempo, and now intensity) into timed note events.
2. **Strummer for every pattern and tempo** (milestone 3): the swinging hand already does down and up strokes; patterns and tempos still need adding.
3. **Sound** (milestone 5): audio from the notes actually played.
4. **Songs with the scripted player** (milestone 15), with the final chord list.
5. **Songs with the learned fretting hand** (milestone 16).

**Intensity** means how hard the strum hits: for the swinging hand, swing speed. It needs one more field in the compiler and loudness in the sound model.

**Songs are for evaluation, not training.** How they are chosen:

1. The user names the first songs.
2. Claude suggests more songs that cover the chords the first ones leave out.
3. The user approves.
4. From this pool, a few are chosen to play in full; others are played from the intro to the first chorus as showcases.

**Voice:** the user will sing over the generated music for the demo and the webpage. A few chosen songs are published in two versions: music only, and music with voice and lyrics, to show the music is accurate, synchronised and realistic enough to sing with. Requirements for the tracks: a steady tempo (or a written tempo map where a song speeds up or slows down); a count-in; standard tuning (G C E A, A4 = 440 Hz); WAV and MIDI exports for recording and alignment. Caution: a vocal recording of a song still under copyright is a cover, and publishing it may need permission depending on where it is posted; public-domain songs avoid this. Check per song before publishing.

**Song pool (updated 2026-11-21).** Chords from Ultimate Guitar ukulele charts (G C E A tuning). Chord status: ✓ passes physics today; R retry (step 1); B barre (needs barre support); 4 fret-4 chord (to be added and tested); N new to the list.

*Kept (user's picks and approved suggestion):*

| Song | Chart | Chords | Strum | Notes |
|---|---|---|---|---|
| Death Bed (Powfu) | user's key; UG's top chart ([3119621](https://tabs.ultimate-guitar.com/tab/powfu/death-bed-coffee-for-your-head-ukulele-3119621)) is the same loop five semitones higher: C Cmaj7 F Fm | G ✓, Gmaj7 B, C ✓, Cm B | **D DU UDU UDU UDU, once per chord** (confirmed) | One four-chord loop for the whole song. Gmaj7 → Cm is the planned barre pair |
| Riptide (Vance Joy) | [1391193](https://tabs.ultimate-guitar.com/tab/vance-joy/riptide-ukulele-1391193), capo 1 | Am G C ✓; bridge Fmaj7 4 (as in UG's [chords ver 2](https://tabs.ultimate-guitar.com/tab/vance-joy/riptide-chords-1237247); the ukulele chart simplifies it to F) | user: **"D D  UDU"**, each space a beat left out: on an eighth-note grid **D · D · · U D U** (1 & 2 & 3 & 4 &), confirmed. Once on Am, once on G, twice on C | Pre-chorus is single strums held. Fastest changes in the pool |
| Can't Help Falling in Love (Elvis Presley) | [1482967](https://tabs.ultimate-guitar.com/tab/elvis-presley/cant-help-falling-in-love-ukulele-1482967), no capo | C Am F G ✓, Em 4; chorus: B7 B, A7 ✓, Dm7 N | **"cozy waltz"** (chosen by Claude at the user's request): per 3/4 bar, D on beat 1 (full, firm), then soft d u on beat 2 and soft d u on beat 3: **D · d u d u**; on the last chord of each line, one soft D held for the bar | 3/4 time at 67 bpm: the only slow song and the only different meter; long holds |

Dropped: Count on Me and Love Story (user, 2026-11-21); suggestions not kept: Five Foot Two, Marry You, Yesterday, Hey Jude, Ain't No Sunshine, Happy Birthday. **The list is final at seven songs** (user, 2026-11-21: enough ground covered and limited demo time); a song is added only if it brings clearly new chords, progression, speed or strumming.

*Added to fill the gaps (approved by the user 2026-11-21, Yesterday was suggested but not picked):*

| Song | Chart | Chords | Fills |
|---|---|---|---|
| Fly Me to the Moon (Frank Sinatra) | [335196](https://tabs.ultimate-guitar.com/tab/frank-sinatra/fly-me-to-the-moon-chords-335196), key Am/C | Am Dm7 G7 Cmaj7 F Dm E7 A7 C E Fm (Am7 and Fmaj7 suggested as options) | G7, Cmaj7, E7, Fm, Am7. Jazz changes: a different musical style |
| Hey, Soul Sister (Train) | [1443848](https://tabs.ultimate-guitar.com/tab/train/hey-soul-sister-ukulele-1443848), no capo, key E | E 4, B 4, C#m 4, A ✓ | E, B (4 3 2 2, new), C#m. The best-known ukulele pop song |
| Stand By Me (Ben E. King) | [73005](https://tabs.ultimate-guitar.com/tab/ben-e-king/stand-by-me-chords-73005), key A | A ✓, F#m ✓, D R, E 4 | F#m, D, E. Very easy to sing |
| Viva la Vida (Coldplay) | [1383292](https://tabs.ultimate-guitar.com/tab/coldplay/viva-la-vida-ukulele-1383292), capo 1 | C ✓, D R, G ✓, Em 4, Bm B | Bm, D. Steady driving rhythm. **Strum (user, 2026-11-23):** `d.d.d.dd.d.dd.d.` on repeat, eighth-note slots at 138 BPM, chords change at slots 1 and 8 (7 + 9 slots: C→D, G→Em). Chart: [songs/viva-la-vida-strum.md](songs/viva-la-vida-strum.md) |

*Coverage:* the seven songs use 23 chords. In no song: Em7, C7, Gm, Bb, D7, Amaj7, Csus4, Gsus2, Caug, Dsus2, Gm7, Eb, Bbm, Bm7 and the barre E. They stay in the benchmark (or appear as passing chords in a varied chorus, if the user approves).

*Song order by coverage (most new chords first, most redundant last; user's request 2026-11-21).* Each song is credited only with chords no earlier song has:

| # | Song | New chords it adds | Count | Also unique |
|---|---|---|---|---|
| 1 | Fly Me to the Moon | C Am F Dm Em E Fm Dm7 G7 Cmaj7 E7 A7 | 12 | jazz changes |
| 2 | Death Bed | G Gmaj7 Cm | 3 | one loop, barre pair |
| 3 | Hey, Soul Sister | A B C#m | 3 | key of E |
| 4 | Stand By Me | D F#m | 2 | |
| 5 | Viva la Vida | Bm | 1 | steady driving rhythm |
| 6 | Riptide | Fmaj7 | 1 | fastest changes; D · D · · U D U strum |
| 7 | Can't Help Falling in Love | B7 | 1 | only 3/4 song; cozy waltz strum; slowest |

Ties are broken toward harder chords first.

*Redundancy:* Stand By Me and Viva la Vida share D; Hey, Soul Sister and Stand By Me share E and A. Each still has a chord only it brings (F#m; Bm; B and C#m).

*New chords from the songs:* Em, Bm, Fmaj7, E, C#m (fret 4, section 1); **B** (4 3 2 2, partial barre at fret 2 with fret 4, from Hey, Soul Sister) and **Dm7** (2 2 1 3, four fingers).

*Capo:* Riptide (capo 1) and Viva la Vida (capo 1) match the record's key only with a capo, which matters when singing over the track. The capo is a separate milestone; without it these songs sound one or two semitones lower.

**Demo set (decided 2026-11-23, user).** The demo plays only parts whose chords are in the frozen table ([chords/chord-table.md](chords/chord-table.md): every open chord except D and Eb, plus barre Dsus2, judged by the sound rule). D is played as **Dsus2** (2 2 0 0, a common substitute). **Dropped from the demo:** Death Bed (needs Gmaj7 and Cm) and Hey, Soul Sister (needs B); both stay in the song pool as written, for a future hand. Sections from the same Ultimate Guitar charts as above.

| Song | What we play | Chords as played | Strum | Tempo |
|---|---|---|---|---|
| Fly Me to the Moon | **whole song** | Am Dm7 G7 Cmaj7 F Dm E7 A7 C E Fm G | island strum `D.DU.UDU` (the benchmark's P3; confirmed by the user 2026-11-29) | about 120 BPM (UkuTabs) |
| Riptide | **whole song** | Am G C, bridge Fmaj7 | `D.D..UDU` (user, confirmed again 2026-11-28), once on Am, once on G, twice on C | about 102 BPM, **to confirm**; plays perfectly up to 160 BPM. Song file: the loop only (bridge not written yet) |
| Stand By Me | **whole song** | A F#m Dsus2 E | `D.mD..m.` (user, 2026-11-28): `m` is a mute (a chunk on beats 2 and 4, made by the strumming hand coming down onto all four strings) | about 118–120 BPM (UkuTabs, Ultimate Guitar) |
| Viva la Vida | **intro, verses, interludes, outro** (the C D G Em loop); choruses left out (their last line needs Bm) | C Dsus2 G Em | `d.d.d.dd.d.dd.d.`, chord changes at slots 1 and 8 (user, 2026-11-23); chart: [songs/viva-la-vida-strum.md](songs/viva-la-vida-strum.md) | 138 BPM (Ultimate Guitar, Hooktheory) |
| Can't Help Falling in Love | **intro and verses**; middle section left out (needs B7) | C G Em Am F | cozy waltz `D.dudu` per 3/4 bar (confirmed) | 67 BPM |

Chords the demo uses: 17 (A, A7, Am, C, Cmaj7, Dm, Dm7, Dsus2, E, E7, Em, F, F#m, Fm, Fmaj7, G, G7). Not one needs a barre. The tightest chord change is Viva la Vida's mid-cycle change: one eighth note (0.22 s) between strums.

Barre chords are closed (2026-11-23, hand-pose log step 55): this hand cannot bend its fingertip joint backward, which they need. So Gmaj7, Cm, B, Bm and B7 stay failed, which is why two songs left the demo and two lost a section.

Public-domain songs can be played in full and published. For modern songs, publishing the user's vocal version is a cover: check what is allowed where it will be posted before publishing.

**What songs add to the RL work:**

- **Long-horizon evaluation:** a song is dozens of chord changes in a row, so errors and drift accumulate, unlike the two-chord benchmark tasks.
- **Realistic task mix:** songs repeat the most common changes and contain rarer ones in bridges, which tests the policy on the distribution it would meet in use.
- **Compositional generalization in context:** a song never practised as a whole, made of practised changes, is a natural held-out test ("practised and unpractised songs" in the demo plan).
- **Timing variation:** tempo changes within a song (slowing down at the end) test whether the chord is ready on time when the deadline moves.
- **Anticipation:** with look-ahead goals, the policy sees the upcoming chord; songs show whether it uses that to prepare early.
- **Intensity:** affects mainly the strumming hand, which is scripted, so for the fretting policy it is a test of robustness to how the other hand behaves, not a new skill. It matters more if the joint two-hand policy (milestone 19) is trained.
- **Caveat:** songs are evaluation material first. Training on whole songs would skew the data toward common changes; the benchmark's balanced split stays the training basis.

## 4. Project webpage

A public page that holds everything the presentation and report cannot: built once results are ready.

- **Style:** minimal and musical. Light background, the wine-red and dark-fretboard palette of the concert ukulele, chord diagrams and staff lines as visual elements, generous white space.
- **Sections:**
  1. The problem, in manipulation terms ([manipulation.md](manipulation.md))
  2. The testbed: ukulele, hands, note detection
  3. The human-like grip: the journey with pictures, including failures and lessons
  4. Chords: diagrams and which pass, with fingerings
  5. Results: scripted reference, RL, held-out tables with matched controls
  6. Songs: videos with sound
  7. Future work: bendable strings ([future/deformable-strings.md](future/deformable-strings.md))
  8. Applications to real-world manipulation
  9. Reproducing the results; links
- **Content sources:** these docs, `outputs/demo/`, the logs.

## 5. After the current goals

Bendable strings, as a separate experiment: [future/deformable-strings.md](future/deformable-strings.md).
