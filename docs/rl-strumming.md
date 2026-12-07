# RL for the strumming hand

**Summary.** From scratch, the first reward (`strum`) never plays a note: the path-tracking reward is earned by resting where the path rests, and the short strokes risk the extra-note penalty, so it skips them. `strum-v2`, also from scratch, with dense rewards for the stroke and an early end when the hand strays, plays held-out patterns and tempos at note F1 0.996 to 0.999 but never mutes. The residual policy plays them at 0.995 to 0.999, closer to the beat than the script (4–5 ms against 11.5 ms), and mutes; trained on a moved ukulele, it keeps playing (0.99, every mute) where an earlier version of the script drops to 0.79. In songs, `strum-v2` fails (song F1 0 to 0.03 with the scripted fretting hand) while `strum-v2-ref`, which also sees the plan preview, plays (0.82 to 0.87); the cause is open.

## The task

| Part | Design |
|---|---|
| Scene | Right Shadow Hand on its stage and elbow hinge, ukulele from the chord table, strings open ([assets/strum_scene_v1.xml](../assets/strum_scene_v1.xml), exported by [strum/strum_scene.py](../strum/strum_scene.py)) |
| Actions (18, 100 Hz) | Stage x, y, z, elbow swing, wrist (2), fingers J4, J3 and coupled J0 (12); thumb held. The swing command leads its target by kv/kp times its rate of change, as the scripted strummer drives the servo |
| Observations | Joint state, strum point, press force per string (±20% gain error, 0.02 N noise), next 4 strokes (time to it, down/up/mute, soft), last action |
| Notes | A finger part pressing a string with at least 0.05 N lets go (below 0.025 N) while the hand sweeps at 0.05 m/s or more; presses of one string within 60 ms are one note. A hit is within ±50 ms of an expected note of the same string and direction. A mute: every string at least 0.05 N during its 60 ms hold. Checked every 2 ms physics step |
| Reward | Hit +1, timing up to +0.5, extra note −0.5, missed note −1, mute ±2, the strum point following the scripted strummer's path (coarse, middle and fine terms), hand on the neck or body, a string pressed above 10 N, action rate |
| Split | [strum/strum_patterns.py](../strum/strum_patterns.py): P1–P8 × 70, 90, 110, 120 BPM. Train 26 pairs; dev P5 at 110, P7 at 90; held-out pairs P6 at 120, P2 at 90, P4 at 70, P7 at 110; held-out tempos 102 and 138 for every pattern |

| Variant | Change |
|---|---|
| strum | The policy produces the whole motion |
| strum-shift | Training only: the ukulele moves by a hidden random amount each episode (±2 mm along and across, ±1 mm off the fretboard; the fretting task's v3-shift) |
| strum-residual | Swing and stage height = the scripted strummer's command + correction; every action a small correction (swing ±0.05 rad, stage ±2 mm, wrist ±0.05 rad, fingers ±0.1); exploration noise starts at 0.1 |
| strum-residual-shift | Both |

Files: [strum/rl_strum/](../strum/rl_strum/) (task), [scripts/rl_strum_selfcheck.py](../scripts/rl_strum_selfcheck.py), [scripts/rl_strum_eval.py](../scripts/rl_strum_eval.py), [slurm/strum_train.sbatch](../slurm/strum_train.sbatch) (self-check, training, train and dev evaluation).

## Checks

**Scene export.** The scripted contact strummer plays the same notes in the exported scene as in the experiment scene: Riptide 80/80 (onset error −1.42 ms in both), Stand By Me 32/32 with 8/8 mutes, Viva la Vida 144/144.

**Self-check** (run first in every job). The scripted strummer, replayed through the policy's actions on all 26 training pairs:

1. the environment's expected notes equal the scripted strummer's (26/26);
2. note F1 1.000 (996/996, no extra notes), mutes 12/12, onset error 11.2 ms (10 ms control);
3. the online note count agrees with `strum.strumming.score` (26/26);
4. the path in the reward equals the scripted plan to 0.0001 mm; the replay scores 0.92 on it;
5. a hidden shift moves the strings but not what the policy observes.

Residual variants replay with zero correction: the same F1 1.000.

## Run log (local, RTX 4060, 2048 environments)

| Design | Iterations | Notes | What it learned |
|---|---:|---|---|
| Path rewarded only while a stroke or mute is due | 40, 300 | 0 | to keep off the strings: extra notes fell from 79% to 8% |
| Path rewarded at all times (coarse and fine, then a middle term; exploration 0.3) | 300, 538 | 0 | path reward flat at 0.6 from iteration 300: 2 mm from the path between strokes, 35 mm behind it during strokes, hovering above the strings |
| + velocity lead in the swing action | 300 | 0 of 2600 | the same, 35.6 mm behind during strokes: it never times the sweep |
| Residual on swing and height only, under hidden shifts | 100 | F1 0.04–0.16 | worse than the script: the 16 full-range actions (wrist, fingers, stage) wreck every stroke |
| Residual on every action, exploration 0.1, under hidden shifts | 100 | F1 0.94 at iteration 80, 99% of notes, mutes 5% | plays and adapts to the moved ukulele; mutes not yet |

A strum gives no partial credit: the sweep (about 55 mm in 50 ms), its timing (±50 ms), its depth (2 mm into the strings) and the release must all line up, and touching the strings at the wrong time costs an extra-note penalty, so keeping away is the easy optimum. The from-scratch runs on the cluster test whether 13 times more experience breaks through (prediction S5 in [experiment-plan-v3.md](experiment-plan-v3.md)).

## Cluster runs (2026-12-03)

`strum`, whole motion learned from scratch, 2000 iterations, 4096 environments, seeds 42, 1, 2 (V100, 1 h 20 min each including evaluation):

| Split | Note F1 | Notes hit | Mutes |
|---|---:|---:|---:|
| Training pairs | 0.003 ± 0.003 | 0.1% | 0% |
| Dev pairs | 0.002 ± 0.002 | 0.1% | 0% |

S5 (F1 ≥ 0.5 on training pairs) failed: 13 times the local experience does not break through. The policy learns to keep off the strings, as locally. strum-residual and strum-residual-shift (3 seeds each) are the conditions that test levels 4 and 5.

**What the from-scratch policy does** (seed 42 rendered; all three measured against the scripted path on the same training patterns, `outputs/demo-rl/strum-from-scratch-diagnosis.png`): it sweeps the full width of the strings (91–109 mm, script 94) and rests where the path rests between strokes, but crosses late or not at all (timing offsets +25, −100 and −195 ms by seed; whole return-and-stroke moves skipped), never presses a string (0% of the time; script 4%), holds its fingers 1–2.5 mm deeper than string level only beside the strings, and keeps 52–70% of its actions at the clip limit. The path rests most of the time, so the tracking reward is earned by resting in the right place; the short strokes risk the extra-note penalty and are dropped. Not a bug: the inputs and the reward are used as written. Future fixes: reward string contact while a stroke is due, pay the depth term only over the strings, penalize saturated actions.

`strum-residual` and `strum-residual-shift`, 2000 iterations, seeds 42, 1, 2 (V100):

| | Training pairs F1 | Dev pairs F1 | Notes hit | Mutes | Onset error |
|---|---:|---:|---:|---:|---:|
| strum (from scratch) | 0.003 | 0.002 | 0.1% | 0% | |
| strum-residual | 0.998 ± 0.001 | 0.995 ± 0.001 | 99.9% | 100% | 4.4–5.4 ms |
| strum-residual-shift | 0.999 ± 0.001 | 0.995 ± 0.004 | 99.9% | 100% | 4.4–4.8 ms |

S1 held for both residual variants; their notes land closer to the beat than the scripted strummer's (11.5 ms). Dev ties the two, so held-out runs once for both.

**Held-out, run once for both** (32 rollouts per pair, `rl_strum_report.py heldout`):

| | Held-out pairs | Held-out tempo 102 BPM | Held-out tempo 138 BPM | Mutes |
|---|---:|---:|---:|---:|
| strum-residual | 0.998 | 0.998 | 0.997 | 99.8% |
| strum-residual-shift | 0.999 | 0.998 | 0.996 | 100% |

S2 held (pairs within 5 points of training). S3: 102 BPM within 5 points as predicted; the predicted 5–20 point loss at 138 BPM, beyond every trained tempo, did not happen. With the residual the scripted motion already covers any pattern and tempo, so this shows the learned corrections carry over, not that learning found the tempo by itself; the moved ukulele (S4) is where the corrections must do the work.

## Scripted strummer under a hidden shift

The scripted strummer replayed through the actions, training pairs:

| Hidden shift | Note F1 | Mutes |
|---|---|---|
| none | 0.998 | 12/12 |
| 2 mm along the strings | 0.998 | 12/12 |
| 2 mm across | 0.998 | 0/12 |
| 1 mm toward the hand | 0.947 (112 extra notes) | 12/12 |
| 1 mm away from the hand | 0.791 (35% missed) | 0/12 |

Measured before the velocity lead moved into the action (replay F1 then 0.998 without shift, now 1.000).

**S4, moved ukulele** (training pairs, 32 rollouts per pair, 3 seeds, `rl_strum_report.py shift`; mean, seed range):

| Hidden shift | Script alone | strum-residual | strum-residual-shift |
|---|---|---|---|
| none | 0.998, 12/12 mutes | 0.998, 100% | 0.999, 100% |
| 2 mm across (each way) | 0.998, 0/12 | 0.992 / 0.995, mutes 5% / 0% | 0.994 / 0.997, mutes 94% / 77% |
| 1 mm toward the hand | 0.947 | 0.968 (0.964–0.975), 100% | 0.991, 100% |
| 1 mm away from the hand | 0.791, 0/12 | 0.918 (0.867–0.952), 81% | 0.993, 100% |

Script alone: measured before the velocity lead moved into the action, as above; not re-measured under shift.

S4 half held: trained on a moved ukulele, the residual plays 0.993 with every mute at 1 mm away, where the script drops to 0.791. The other half failed: strum-residual, never trained on a shift, did not fall with the script (0.918, mutes 81%); its corrections already recover most of the loss. Moving across the strings is where shift training is needed: without it, mutes fail as in the script.

## Finger drift in long episodes

Each finger's two outer joints (J1, J2) are driven by one tendon that sets only their sum; unlike the fretting hand, the strumming hand has no constraint keeping them equal. Under repeated strokes the split creeps: over 25 s of Viva la Vida, middle finger J1 −0.097 rad and J2 +0.097 rad, index finger ±0.08, ring finger ±0.04. The strum point rises from 0.13 to 1.1 mm above its stroke depth, and soft strokes (1.5 mm deep) stop reaching the G string after about 9 s: 258 of 288 notes with both hands scripted. 100 solver iterations instead of 20 change nothing (260/288, the same drift). Training episodes (6 s) reach about 0.7 mm. Fix for the next scene version: a J1 = J2 equality per finger, as in the fretting hand; it changes the scene, so it needs new strumming runs.

## strum-v2: the whole motion, with shaping (2026-12-04)

From scratch the policy learned to hover beside the strings: a stroke at the wrong time costs four extra notes and four misses, more than not striking at all, and nothing paid for moving through the strings on time. `strum-v2` keeps the full action (not residual) and the same scoring, and changes what training pays for ([strum/rl_strum/mdp.py](../strum/rl_strum/mdp.py), section strum-v2):

| Change | What it does |
|---|---|
| `sweep` (weight 1) | During a stroke, the strum point's speed across the strings matches the plan's (about 1 m/s) |
| `stroke_track` (weight 2) | The path term again, during strokes only (where earlier policies fell 35 mm behind) |
| `near` (weight 0.5) | A pluck of the right string and direction up to 150 ms from an expected note earns partial credit (still scored as an extra note) |
| `extra` ramped | The extra-note penalty grows from 20% to full over the first 400 iterations |
| `off_path` (training only) | The episode ends after 30 ms more than 4 cm across or 1.5 cm above or below the plan; the limits start at 12 cm and 5 cm and tighten over 1000 iterations |
| Critic input | The plan's strum point now and up to 80 ms ahead |

`strum-v2-ref` also gives the actor that plan preview (a tracking input). The policy still produces every joint target.

**Shaping check** ([scripts/rl_strum_shaping_check.py](../scripts/rl_strum_shaping_check.py), run by `strum_train.sbatch` before training): the scripted strummer, replayed through the actions with the early stop at its final limits, on all 26 training pairs (first 2.5 s, CPU): no episode stopped, note F1 1.000 (392 hits, 0 extras), sweep 0.80 and stroke_track 0.91 during strokes. Random actions (std 0.3) at the starting limits: 7 of 26 episodes stopped within 1 s.

Runs: `bash slurm/submit_v4.sh` (6000 iterations, seeds 42, 1, 2; train and dev scored at the end of each job).

## Round 4 results and strum-v3-ref (2026-12-05)

Round 4, three seeds, 6000 iterations, note F1: strum-v2 0.997 train, 0.984 dev, 0.999 held-out pairs, 0.996 held-out tempos (102 and 138 BPM); strum-v2-ref 0.995, 0.978, 0.999, 0.995. Onset error 4 to 5 ms. No mute landed in any run (0 of 12 on the training pairs). In songs with the learned fretting hand, strum-v2-ref plays (rhythm F1 0.87 to 0.95) and strum-v2 does not (0 to 0.66), although both pass the held-out tempos; the cause is open (round 5 diagnostic: both with the scripted fretting hand).

`strum-v3-ref` = strum-v2-ref + `mute_press` (weight 1): from 20 ms before a mute to the end of its hold, the mean over the four strings of force / ON_N, capped at 1. A mute counts only when every string reaches ON_N during the hold, so the mute reward alone gave no signal for getting partway. Shaping check, scripted replay (26 pairs, first 2.2 s): no early stop, note F1 1.000, mute_press 0.36 during mutes (the scripted press is brief), 4 mutes landed.
