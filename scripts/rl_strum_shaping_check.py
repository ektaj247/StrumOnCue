"""Check for the strum-v2 shaping (run before strum-v2 training): the scripted strummer, replayed through the policy's
actions in the training environment, must never trip the training-only early stop and must score well on the new
shaping terms; random actions must trip it.

    python scripts/rl_strum_shaping_check.py [--variant strum-v2] [--pairs 26] [--seconds 5.5]

Checks:
  1. replay: no episode ends early (off_path), over every pair of the training split;
  2. replay: during strokes, sweep >= 0.5 and stroke_track >= 0.5 on average (the plan is what they reward);
  3. replay: note F1 >= 0.95 with the early stop active (same notes as the self-check);
  4. random actions (exploration-sized), with the loose limits training starts with: reported (how many ended).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments/hand_pose'))
sys.path.insert(0, str(ROOT / 'scripts'))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from rl_strum_selfcheck import ADVANCE, episode_events, scripted  # noqa: E402
from strum.rl_strum import mdp  # noqa: E402
from strum.rl_strum.env_cfg import VARIANTS, make_strum_env_cfg  # noqa: E402
from strum.strum_patterns import combos  # noqa: E402


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--variant', default='strum-v2')
    a.add_argument('--pairs', type=int, default=None, help='first N training pairs (default: all)')
    a.add_argument('--seconds', type=float, default=None, help='replay length (default: the whole episode)')
    a.add_argument('--random-std', type=float, default=.3)
    args = a.parse_args()
    if not VARIANTS[args.variant].get('shaping'):
        sys.exit(f'{args.variant} has no strum-v2 shaping')
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    cfg = make_strum_env_cfg(split='train', variant=args.variant)
    assert 'off_path' in cfg.terminations, 'the training environment should have the early stop'
    # The replay is held to the final (tightest) limits; the random-action check below uses the starting ones.
    cfg.terminations['off_path'].params = {'ramp_steps': 0}
    cfg.events.pop('instrument_shift', None)
    cfg.commands['strokes'].lead_in_s = (.5, .5)
    cfg.events['reset_hand'].params['noise'] = 0.
    n = args.pairs or len(combos('train'))
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    term = mdp._command(env)
    term.assign(torch.arange(n, device=device) % len(combos('train')))
    env.reset()
    action = env.action_manager.get_term('strum')
    swing_col = mdp.ACTION_JOINTS.index('right_swing')
    z_col = mdp.ACTION_JOINTS.index('right_stage_z')
    players = [scripted(*episode_events(term, i))[2] for i in range(n)]

    failures = []
    seconds = args.seconds or (env.max_episode_length_s - .25)
    steps = int(seconds / env.step_dt)
    ended = torch.zeros(n, dtype=torch.bool, device=device)
    sweep_sum = track_sum = window_steps = 0.
    near_sum = 0.
    mute_sum = mute_steps = 0.
    for k in range(steps):
        t = k * env.step_dt + 3 * env.physics_dt + ADVANCE
        targets = action._offset.repeat(n, 1)
        for i, st in enumerate(players):
            y, z = st.plan(t)
            targets[i, swing_col] = st.angle_for(y)
            targets[i, z_col] = st.stage_home[2] + z
        with torch.inference_mode():
            _, _, terminated, _, _ = env.step(action.to_action(targets).clamp(-1., 1.))
            ended |= terminated.bool()
            window = mdp.stroke_window(term, term.episode_time()).float()
            sweep_sum += (mdp.sweep(env) * window).sum().item()
            track_sum += (mdp.stroke_track(env) * window).sum().item()
            near_sum += mdp.notes_near(env).sum().item()
            window_steps += window.sum().item()
            mwin = mdp.mute_window(term, term.episode_time()).float()
            mute_sum += (mdp.mute_press(env) * mwin).sum().item()
            mute_steps += mwin.sum().item()
    print(f'1. replay, {n} pairs, {seconds:.1f} s: episodes ended early by off_path: {int(ended.sum())}/{n}')
    if ended.any():
        failures.append('replay tripped the early stop')
    sw, tr = sweep_sum / max(window_steps, 1), track_sum / max(window_steps, 1)
    print(f'2. replay during strokes ({int(window_steps)} env-steps): sweep {sw:.3f}, stroke_track {tr:.3f}; '
          f'near-miss credit {near_sum:.2f} in total')
    if sw < .5 or tr < .5:
        failures.append('replay scores low on the shaping terms')
    if mute_steps:
        mp = mute_sum / mute_steps
        print(f'   replay during mutes ({int(mute_steps)} env-steps): mute_press {mp:.3f}, mutes landed '
              f'{int(term.counts["mutes_ok"].sum())}')
        if VARIANTS[args.variant].get('mute_press') and mp < .25:   # scripted replay: about 0.36
            failures.append('replay scores low on mute_press')
    c = {k: v.cpu().numpy() for k, v in term.counts.items()}
    judged = c['hits'] + c['misses']
    f1 = 2 * c['hits'].sum() / max(judged.sum() + c['hits'].sum() + c['extras'].sum(), 1)
    print(f'3. replay note F1 (notes judged so far): {f1:.3f}  hits {int(c["hits"].sum())} '
          f'extras {int(c["extras"].sum())} misses {int(c["misses"].sum())}')
    if f1 < .95:
        failures.append('replay note F1 below 0.95')

    env.termination_manager.get_term_cfg('off_path').params = {'ramp_steps': 10 ** 12}
    env.reset()
    ended[:] = False
    for k in range(int(1. / env.step_dt)):
        with torch.inference_mode():
            noise = args.random_std * torch.randn(n, action.action_dim, device=device)
            _, _, terminated, _, _ = env.step(noise.clamp(-1., 1.))
            ended |= terminated.bool()
    print(f'4. random actions (std {args.random_std}), starting limits, 1 s: episodes ended early: '
          f'{int(ended.sum())}/{n}')
    env.close()
    if failures:
        sys.exit('SHAPING CHECK FAILED: ' + '; '.join(failures))
    print('shaping check passed')


if __name__ == '__main__':
    main()
