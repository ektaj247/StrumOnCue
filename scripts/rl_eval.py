"""Score a trained policy on every chord change of one split.

Each rollout starts holding the source chord, is given the target chord, and
has --period seconds. A rollout that terminates for any reason before the
period ends is a failure. Two rules, as in the rest of the project:

  * sound rule (main score, strum/sound_rule.py): sound_held when every string
    sounds its target fret, unmuted, for at least 95% of the final second;
    ready time: from when the chord sounds right and stays right to the end of
    the period, and ready_within: the share of rollouts ready within each demo
    song's tightest change window (on cue at that tempo). Resolution: one
    policy step (20 ms).
  * strict rule (second score): held when the target chord is correctly
    fretted for at least 95% of the final second, and clean when in addition
    no unwanted contact occurred at any point.

    python scripts/rl_eval.py --checkpoint <model_N.pt> --split train --output <folder>
    python scripts/rl_eval.py --checkpoint <model_N.pt> --split dev --output <folder>
    python scripts/rl_eval.py --checkpoint <model_N.pt> --split heldout --output <folder>

dev may be scored as often as needed while tuning. Run heldout only once,
after the training setup is frozen. Chord changes are scored in batches of at
most --max-envs simulated copies.
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402

from strum.rl import mdp  # noqa: E402
from strum.rl.chords import ROOT, TABLE, load_table, pairs  # noqa: E402
from strum.rl.env_cfg import SOUND_SENSORS, fret_ppo_cfg, make_fret_env_cfg, set_physics_dt  # noqa: E402
from strum.sound_rule import WINDOWS_S, sounds_right  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'dev', 'heldout', 'chordout', 'all'], required=True)
    parser.add_argument('--physics-dt', type=float, default=None,
                        help='physics step in s (policy step stays 20 ms); 0.002 as in the two-hand scene')
    parser.add_argument('--variant', default='v2', help='condition the policy was trained in (env_cfg.VARIANTS)')
    parser.add_argument('--shift-mm', type=float, nargs=3, default=(0., 0., 0.), metavar=('X', 'Y', 'Z'),
                        help='move the ukulele without telling the policy: along the strings, across, off the fretboard')
    parser.add_argument('--rollouts', type=int, default=256, help='rollouts per chord change')
    parser.add_argument('--period', type=float, default=3., help='seconds allowed per chord change')
    parser.add_argument('--deadline-ms', type=float, default=None,
                        help='v3-timing: the strum deadline the policy is told, the same for every change')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-envs', type=int, default=4096, help='simulated copies per batch')
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, required=True, help='folder for results.csv and summary.json')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    table = load_table()
    names = table['chord_names']
    todo = pairs(table, a.split)
    cfg = make_fret_env_cfg(split=a.split, sound=True, variant=a.variant)
    cfg.events.pop('instrument_shift', None)      # shifts here come only from --shift-mm
    if a.physics_dt:
        set_physics_dt(cfg, a.physics_dt)
    cfg.seed = a.seed
    per_batch = max(1, a.max_envs // a.rollouts)          # chord changes per batch
    cfg.scene.num_envs = min(len(todo), per_batch) * a.rollouts
    cfg.commands['chord'].resampling_time_range = (a.period, a.period)
    cfg.commands['chord'].hold_probability = 0.
    if a.deadline_ms is not None:
        cfg.commands['chord'].deadline_s = a.deadline_ms / 1000.
    cfg.episode_length_s = 1e6
    agent = fret_ppo_cfg()
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=a.device), clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(env, asdict(agent), device=a.device)
    runner.load(str(a.checkpoint), load_cfg={'actor': True}, strict=True, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
    base = env.unwrapped
    term = base.command_manager.get_term('chord')
    if any(a.shift_mm):
        mdp.set_instrument_shift(base, torch.tensor(a.shift_mm) / 1000.)
    chords = mdp._chords(base)
    steps = int(round(a.period / base.step_dt)) - 1      # stop before the target would change
    edges = torch.tensor(table['fret_edges'], device=a.device)
    goal_frets = torch.tensor([table['chords'][c]['frets'] for c in names], device=a.device, dtype=torch.float)

    def sound_now():
        """(sounds right, measurement incomplete) per copy under the sound rule, for the current target."""
        origin = base.scene['ukulele'].data.root_link_pos_w[:, None]
        force, x, over = [], [], []
        for name in SOUND_SENSORS:
            data = base.scene[name].data                  # found [envs, slots]; force, pos [envs, slots, 3]
            force.append(data.force[..., 0].abs() * (data.found > 0))
            x.append((data.pos - origin)[..., 0])
            over.append(data.found.max(dim=-1).values > data.found.shape[-1])
        overflow = torch.stack(over, dim=-1).any(dim=-1)
        ok = sounds_right(torch.stack(force, dim=1), torch.stack(x, dim=1), edges, goal_frets[term.target])
        return ok & ~overflow, overflow

    n = len(todo) * a.rollouts
    zeros = lambda *shape: torch.zeros(n, *shape, device=a.device)
    first_ok = torch.full((n,), float('nan'), device=a.device)
    ok_steps, ended, held, clean = zeros(), zeros().bool(), zeros().bool(), zeros().bool()
    sound_held, sound_over = zeros().bool(), zeros()
    ready_s = torch.full((n,), float('nan'), device=a.device)
    # Diagnostics over the judged window: which finger is missing, and why.
    finger_ok, pad_error, unwanted_steps, judged = zeros(4), zeros(4), zeros(), zeros()
    press = zeros()          # weakest pressing force of the chord's fingers, summed over the judged window
    index = torch.arange(n, device=a.device) // a.rollouts
    window = None
    for begin in range(0, len(todo), per_batch):
        batch = todo[begin:begin + per_batch]
        # Pad the last batch by repeating its final change; padded copies are not scored.
        padded = batch + [batch[-1]] * (base.num_envs // a.rollouts - len(batch))
        local = torch.arange(base.num_envs, device=a.device) // a.rollouts
        source = torch.tensor([names.index(x) for x, _ in padded], device=a.device)[local]
        target = torch.tensor([names.index(y) for _, y in padded], device=a.device)[local]
        term.assign(source, target)
        obs, _ = env.reset()
        assert bool((term.source == source).all() and (term.target == target).all())
        rows_here = slice(begin * a.rollouts, (begin + len(batch)) * a.rollouts)
        keep = slice(0, len(batch) * a.rollouts)
        b_first = torch.full((base.num_envs,), float('nan'), device=a.device)
        b_ok = torch.zeros(base.num_envs, device=a.device)
        b_ended = torch.zeros(base.num_envs, dtype=torch.bool, device=a.device)
        b_finger, b_pad = torch.zeros(base.num_envs, 4, device=a.device), torch.zeros(base.num_envs, 4, device=a.device)
        b_unwanted, b_judged = torch.zeros(base.num_envs, device=a.device), torch.zeros(base.num_envs, device=a.device)
        b_press = torch.zeros(base.num_envs, device=a.device)
        b_sound_win, b_sound_over = torch.zeros(base.num_envs, device=a.device), torch.zeros(base.num_envs, device=a.device)
        b_last_bad = torch.full((base.num_envs,), -1, dtype=torch.long, device=a.device)
        with torch.inference_mode():
            for step in range(steps):
                obs, _, dones, _ = env.step(policy(obs))
                # A rollout that ended early was reset by the env; whatever it does
                # afterwards belongs to a different rollout.
                b_ended |= dones.bool()
                state = mdp.contact_state(base)
                ok = state['chord_ok'] & ~b_ended
                in_window = (term.time_left <= term.cfg.hold_window_s) & ~b_ended
                error, assigned = mdp._pad_error(base)
                b_finger += (state['correct'] | ~assigned) * in_window[:, None]
                b_pad += error.norm(dim=-1) * assigned * in_window[:, None]
                b_unwanted += (state['unwanted'] >= mdp.FORCE_THRESHOLD) & in_window
                b_judged += in_window
                # Force of each assigned finger on its own string; the chord is as strong as its weakest press.
                own = state['force'].gather(2, chords.string[term.target].clamp(min=0)[..., None])[..., 0]
                weakest = torch.where(assigned, own, torch.full_like(own, float('inf'))).min(dim=1).values
                b_press += torch.where(assigned.any(dim=1), weakest, torch.zeros_like(weakest)) * in_window
                b_first = torch.where(ok & b_first.isnan(), torch.full_like(b_first, (step + 1) * base.step_dt), b_first)
                b_ok += ok
                sound_ok, sound_overflow = sound_now()
                sound_ok &= ~b_ended
                b_sound_win += sound_ok & in_window
                b_sound_over += sound_overflow
                b_last_bad = torch.where(sound_ok, b_last_bad, torch.full_like(b_last_bad, step))
        b_held, b_clean = term.period_result()
        b_held, b_clean = b_held & ~b_ended, b_clean & ~b_ended
        b_sound_held = (b_sound_win >= term.cfg.required_hold_fraction * b_judged.clamp(min=1.)) & (b_judged > 0) & ~b_ended
        # The state after step i is at (i + 1) * step_dt; right from the step after the last wrong one to the end.
        b_ready = torch.where(b_last_bad < steps - 1, (b_last_bad + 2).float() * base.step_dt,
                              torch.full_like(b_first, float('nan')))
        # The run stops one step before the target would change, so the judged
        # window is one or two policy steps short of hold_window_s.
        if (~b_ended[keep]).any():
            w = int(term.window_steps[keep][~b_ended[keep]].min())
            window = w if window is None else min(window, w)
        for full, part in ((first_ok, b_first), (ok_steps, b_ok), (ended, b_ended), (held, b_held), (clean, b_clean),
                           (finger_ok, b_finger), (pad_error, b_pad), (unwanted_steps, b_unwanted), (judged, b_judged),
                           (sound_held, b_sound_held), (sound_over, b_sound_over), (ready_s, b_ready), (press, b_press)):
            full[rows_here] = part[keep]
        print(f'scored changes {begin + 1}-{begin + len(batch)} of {len(todo)}', flush=True)
    window = window or 0
    assert ended.all() or window >= round(term.cfg.hold_window_s / base.step_dt) - 2, 'incomplete hold window'

    def within(ready):
        return {f'{w:.3f}': round(float((ready <= w).float().mean()), 4) for w in WINDOWS_S}

    rows = []
    scale = judged.clamp(min=1.)
    for i, (s, t) in enumerate(todo):
        mine = index == i
        used = [f for f, _, _ in table['chords'][t]['fingering']]
        fingers = {f: {'correct_fraction': round(float((finger_ok[mine, k] / scale[mine]).mean()), 3),
                       'pad_error_mm': round(float((pad_error[mine, k] / scale[mine]).mean()) * 1000, 2)}
                   for k, f in enumerate(mdp.FINGERS) if f in used}
        ready = ready_s[mine]
        rows.append({'source': s, 'target': t, 'rollouts': int(mine.sum()), 'terminated': int(ended[mine].sum()),
                     'sound_held': float(sound_held[mine].float().mean()),
                     'median_ready_s': round(float(ready.nanmedian()), 3) if (~ready.isnan()).any() else None,
                     'ready_within': json.dumps(within(ready)),
                     'sound_overflow_steps': int(sound_over[mine].sum()),
                     'held': float(held[mine].float().mean()), 'clean': float(clean[mine].float().mean()),
                     'chord_ok_time_fraction': float((ok_steps[mine] / steps).mean()),
                     'reached': float((~first_ok[mine].isnan()).float().mean()),
                     'median_time_to_chord_s': round(float(first_ok[mine].nanmedian()), 2) if (~first_ok[mine].isnan()).any() else None,
                     'window_unwanted_fraction': round(float((unwanted_steps[mine] / scale[mine]).mean()), 3),
                     'weakest_press_N': round(float((press[mine] / scale[mine]).mean()), 4),
                     'fingers': json.dumps(fingers)})
    with (a.output / 'results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {'checkpoint': str(a.checkpoint), 'split': a.split, 'variant': a.variant, 'shift_mm': list(a.shift_mm), 'physics_dt': a.physics_dt, 'deadline_ms': a.deadline_ms,
               'weakest_press_N': float((press / scale).mean()), 'period_s': a.period, 'rollouts_per_pair': a.rollouts,
               'seed': a.seed, 'fretboard_rule': table['fretboard_rule'], 'force_threshold_N': mdp.FORCE_THRESHOLD,
               'required_hold_fraction': term.cfg.required_hold_fraction, 'hold_window_s': term.cfg.hold_window_s, 'hold_window_steps_judged': window,
               'sound_rule': 'strum/sound_rule.py', 'sound_held': float(sound_held.float().mean()),
               'ready_within': within(ready_s), 'windows_s': {f'{w:.3f}': name for w, name in WINDOWS_S.items()},
               'ready_resolution_s': base.step_dt, 'sound_overflow_steps': int(sound_over.sum()),
               'held': float(held.float().mean()), 'clean': float(clean.float().mean()),
               'terminated': int(ended.sum()), 'table': str(TABLE.relative_to(ROOT)), 'pairs': rows}
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for row in rows:
        print(f"{row['source']:>6} -> {row['target']:<6}  sound {row['sound_held']:.3f}  ready {row['median_ready_s']}  "
              f"held {row['held']:.3f}  clean {row['clean']:.3f}  time to chord {row['median_time_to_chord_s']}")
        if row['held'] < .95:
            print(f"      in the last second: unwanted contact {row['window_unwanted_fraction']:.0%} of the time; "
                  f"per finger {row['fingers']}")
    print(f"{a.split.upper()}: sound rule {summary['sound_held']:.3f} (ready within the song windows "
          f"{summary['ready_within']}); strict held {summary['held']:.3f}, clean {summary['clean']:.3f} over {n} rollouts, "
          f"{summary['terminated']} terminated early, {summary['sound_overflow_steps']} copy-steps with too many string contacts")
    print('Saved', a.output / 'summary.json')
    env.close()


if __name__ == '__main__':
    main()
