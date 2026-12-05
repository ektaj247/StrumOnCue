"""Self-check for strumming RL: replay the scripted contact strummer through the policy's action interface.

    python scripts/rl_strum_selfcheck.py [--split train] [--variant strum-shift] [--native] [--shift-mm 0 0 1]

Every (pattern, tempo) pair of the split runs in its own env. At each policy step the scripted strummer
(experiments/hand_pose/strum_contact.py) gives the swing and stage-height commands, converted to actions; everything
else holds the neutral pose. Checks:
  1. the env's expected notes equal the scripted strummer's;
  2. note F1 from the env's own pluck detection >= 0.95 over the split, and every mute lands;
  3. the env's online note count agrees with strum.strumming.score on the recorded notes;
  4. the reference motion equals the scripted strummer's plan, and the replay follows it (track reward mean >= 0.5);
  5. a hidden ukulele shift moves the strings but not what the policy observes.
--native also runs the scripted strummer in plain MuJoCo (2 ms control) on the same events, for reference.
--shift-mm replays on a ukulele moved without telling the scripted strummer (how much shift a fixed script
tolerates); checks 2 and 4 are then reported, not required.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments/hand_pose'))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import strum_contact as sc  # noqa: E402
import swing  # noqa: E402
import strum.strumming as strumming  # noqa: E402
from strum.rl_strum import mdp  # noqa: E402
from strum.rl_strum.env_cfg import make_strum_env_cfg  # noqa: E402
from strum.rl_strum.scene import META, SCENE  # noqa: E402
from strum.ukulele import OPEN_MIDI  # noqa: E402

ADVANCE = .014       # the scripted strummer's command lead (strum_patterns.ADVANCE)


def scripted(events, soft):
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    return m, d, sc.ContactStrummer(m, d, swing.strumming_profile(), [0, 0, 0, 0], events, soft=soft)


def episode_events(term, i):
    kinds = {mdp.DOWN: 'D', mdp.UP: 'U', mdp.MUTE: 'M'}
    events, soft = [], []
    for t, k, s in zip(term.time[i].tolist(), term.kind[i].tolist(), term.soft[i].tolist()):
        if k != mdp.NONE:
            events.append((t, kinds[k]))
            if s:
                soft.append(t)
    return events, soft


def native(events, soft, until):
    m, d, st = scripted(events, soft)
    while d.time < until:
        st.control(d)
        mujoco.mj_step(m, d)
        st.observe(d)
    r = strumming.score(st.expected, st.plucks)
    muted = sum(all(v >= sc.ON_N for v in f.values()) for f in st.mute_force.values())
    return r, muted


class _one:
    """One env's slots repeated over a batch of times, to evaluate the reference at many times at once."""

    def __init__(self, term, i, n):
        for name in ('kind', 'time', 'soft'):
            setattr(self, name, getattr(term, name)[i:i + 1].expand(n, -1))


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--split', default='train')
    a.add_argument('--native', action='store_true')
    a.add_argument('--offset-substeps', type=float, default=3.)
    a.add_argument('--variant', default='strum')
    a.add_argument('--shift-mm', type=float, nargs=3, default=(0., 0., 0.), metavar=('X', 'Y', 'Z'))
    args = a.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    cfg = make_strum_env_cfg(split=args.split, variant=args.variant)
    cfg.terminations.pop('off_path', None)          # strum-v2 training-only early stop
    cfg.events.pop('instrument_shift', None)        # the replay runs on the ukulele where it belongs (or --shift-mm)
    cfg.commands['strokes'].lead_in_s = (.5, .5)
    cfg.events['reset_hand'].params['noise'] = 0.
    from strum.strum_patterns import combos
    n = len(combos(args.split))
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    term = mdp._command(env)
    term.assign(torch.arange(n, device=device))
    env.reset()
    shifted = any(args.shift_mm)
    if shifted:
        mdp.set_instrument_shift(env, torch.tensor(args.shift_mm, device=device) / 1000.)
        print(f'   ukulele moved by {args.shift_mm} mm, not told to the scripted strummer')
    term.log = []
    action = env.action_manager.get_term('strum')
    swing_col = mdp.ACTION_JOINTS.index('right_swing')
    z_col = mdp.ACTION_JOINTS.index('right_stage_z')
    failures = []

    players, expected_ok = [], 0
    for i in range(n):
        events, soft = episode_events(term, i)
        _, _, st = scripted(events, soft)
        players.append(st)
        onset = term.onset[i].cpu().numpy()
        ours = sorted(('GCEA'[s], float(t)) for t, s in zip(onset.ravel(), np.tile(range(4), len(onset)))
                      if np.isfinite(t))
        theirs = sorted((e['string'], e['onset_s']) for e in st.expected)
        # float32 on the GPU: equal to within a microsecond
        expected_ok += len(ours) == len(theirs) and all(x[0] == y[0] and abs(x[1] - y[1]) < 1e-6 * max(1., y[1])
                                                         for x, y in zip(ours, theirs))
        if i == 0 and not expected_ok:
            print('   first differences:', [(x, y) for x, y in zip(ours, theirs) if x != y][:3], len(ours), len(theirs))
    print(f'1. expected notes equal the scripted strummer\'s: {expected_ok}/{n}')
    if expected_ok != n:
        failures.append('expected notes')

    steps = int((env.max_episode_length_s - .25) / env.step_dt)
    sweep_sum = sweep_steps = 0
    for k in range(steps):
        t = k * env.step_dt + args.offset_substeps * env.physics_dt + ADVANCE
        targets = action._offset.repeat(n, 1)
        for i, st in enumerate(players):
            y, z = st.plan(t)
            targets[i, swing_col] = st.angle_for(y)          # the action adds the velocity lead
            targets[i, z_col] = st.stage_home[2] + z
        with torch.inference_mode():
            if action.cfg.residual:          # zero correction: the action's own scripted command must play the notes
                env.step(torch.zeros(n, action.action_dim, device=device))
            else:
                env.step(action.to_action(targets).clamp(-1., 1.))
            r = mdp.track(env)
        sweep_sum += r.sum().item()
        sweep_steps += len(r)

    c = {k: v.cpu().numpy() for k, v in term.counts.items()}
    f1 = 2 * c['hits'] / np.maximum(c['expected'] + c['hits'] + c['extras'], 1)
    total_f1 = 2 * c['hits'].sum() / (c['expected'].sum() + c['hits'].sum() + c['extras'].sum())
    print(f'2. replay through the action interface: note F1 {total_f1:.3f} (per pair min {f1.min():.3f}), '
          f'hits {int(c["hits"].sum())}/{int(c["expected"].sum())}, extra {int(c["extras"].sum())}, '
          f'mutes {int(c["mutes_ok"].sum())}/{int(c["mutes"].sum())}, '
          f'onset error {1000 * c["onset_err"].sum() / max(c["hits"].sum(), 1):.1f} ms')
    for i in np.argsort(f1)[:5]:
        print(f'     {term.combos[i]}: F1 {f1[i]:.3f}, hits {int(c["hits"][i])}/{int(c["expected"][i])}, '
              f'extra {int(c["extras"][i])}, mutes {int(c["mutes_ok"][i])}/{int(c["mutes"][i])}')
    if not shifted and (total_f1 < .95 or c['mutes_ok'].sum() < c['mutes'].sum()):
        failures.append('replay F1 or mutes')

    times = torch.linspace(0., env.max_episode_length_s, 3001, device=device)
    worst = 0.
    for i, st in enumerate(players[:8]):
        ours = torch.stack([torch.stack(mdp.reference(_one(term, i, len(times)), times)) for _ in range(1)])[0]
        theirs = torch.tensor([st.plan(float(t)) for t in times.cpu()], device=device).T
        worst = max(worst, float((ours - theirs).abs().max()))
    print(f'4. reference equals the scripted plan to {worst * 1000:.4f} mm (8 pairs, 3001 times each); '
          f'replay follows it: track reward mean {sweep_sum / max(sweep_steps, 1):.2f}')
    if worst > 1e-5 or (not shifted and sweep_sum / max(sweep_steps, 1) < .5):
        failures.append('reference motion')

    agree = 0
    for i, st in enumerate(players):
        played = [{'string': 'GCEA'[s], 'pitch': OPEN_MIDI[s],
                   'direction': 'D' if direction[i] == mdp.DOWN else 'U', 'onset_s': float(t[i])}
                  for t, new, direction, _ in term.log for s in range(4) if new[i, s]]
        r = strumming.score(st.expected, played)
        agree += r['tp'] == int(c['hits'][i]) and r['fp'] == int(c['extras'][i])
    print(f'3. online note count agrees with strum.strumming.score: {agree}/{n}')
    if agree != n:
        failures.append('note count')

    if args.native:
        tp = fn = fp = muted = mutes = 0
        for i in range(n):
            events, soft = episode_events(term, i)
            r, mu = native(events, soft, steps * env.step_dt)
            tp, fn, fp = tp + r['tp'], fn + r['fn'], fp + r['fp']
            muted, mutes = muted + mu, mutes + sum(1 for _, kind in events if kind == 'M')
        print(f'   native scripted strummer (plain MuJoCo, 2 ms control): F1 {2 * tp / (2 * tp + fn + fp):.3f}, '
              f'missed {fn}, extra {fp}, mutes {muted}/{mutes}')

    with torch.inference_mode():
        mdp.set_instrument_shift(env, torch.zeros(3, device=device))
        env.sim.forward()
        seen_before, true_before = mdp.strum_point(env).clone(), mdp.tip_position(env).clone()
        shift = torch.tensor([.001, .002, .001], device=device)
        mdp.set_instrument_shift(env, shift)
        env.sim.forward()
        moved = float((true_before - mdp.tip_position(env) - shift).abs().max())
        hidden = float((mdp.strum_point(env) - seen_before).abs().max())
        mdp.set_instrument_shift(env, torch.zeros(3, device=device))
    print(f'5. hidden ukulele shift: true frame off by {moved * 1000:.4f} mm, observed point moved {hidden / 20 * 1000:.4f} mm')
    if moved > 1e-5 or hidden > 1e-4:
        failures.append('hidden shift')

    print('SELF-CHECK', 'FAILED: ' + ', '.join(failures) if failures else 'PASSED', f'({device})')
    return not failures


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
