"""Checks of the RL environment's contact bookkeeping. Run before training.

    python scripts/rl_selfcheck.py                        # GPU if present, else CPU
    python scripts/rl_selfcheck.py --variant v3-residual    # an experiment condition

1. Holding each chord's calibrated command keeps the chord correct.
2. Changing the target inside an env step changes the verdict at once.
3. Envs that restart do not inherit contact history from their last episode.
4. A contact that exists only between policy steps is still counted.
5. More hand contacts than the sensor keeps is reported, not ignored.
6. A hidden shift moves the ukulele, not what the policy observes.
7. v3-timing: the strum deadline counts down and the strum reward follows the chord.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from strum.rl import mdp  # noqa: E402
from strum.rl.env_cfg import make_fret_env_cfg, set_physics_dt  # noqa: E402
from strum.rl.chords import load_table  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--physics-dt', type=float, default=None,
                        help='physics step in s (policy step stays 20 ms); 0.002 as in the two-hand scene')
    parser.add_argument('--variant', default='v2')
    a = parser.parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    cfg = make_fret_env_cfg(variant=a.variant)
    cfg.events.pop('instrument_shift', None)      # holds are checked on the ukulele where it belongs
    if a.physics_dt:
        set_physics_dt(cfg, a.physics_dt)
    cfg.scene.num_envs = 2 * len(load_table()['chords'])      # every chord held twice
    cfg.events['reset_to_chord'].params['noise'] = 0.
    cfg.episode_length_s = 1e6
    cfg.commands['chord'].resampling_time_range = (1e6, 1e6)
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    term = env.command_manager.get_term('chord')
    act = env.action_manager.get_term('fingers')
    chords = term.chords
    every = torch.arange(env.num_envs, device=device) % len(chords.names)
    term.assign(every, every)                     # target = starting chord: a pure hold
    env.reset()
    failures = []

    def check(name, passed, detail=''):
        print(('PASS  ' if passed else 'FAIL  ') + name + (f'  [{detail}]' if detail else ''))
        if not passed:
            failures.append(name)

    hold = act.to_action(torch.cat([chords.joint_cmd[every], chords.tendon_cmd[every]], dim=-1))
    ok = torch.zeros(env.num_envs, device=device)
    steps = 100
    for _ in range(steps):
        env.step(hold)
        ok += mdp.contact_state(env)['chord_ok']
    worst = {chords.names[c]: float((ok[every == c] / steps).min()) for c in range(len(chords.names))}
    check('1 calibrated holds stay correct', min(worst.values()) >= .95, f'worst fraction per chord {worst}')

    before = mdp.contact_state(env)['chord_ok'].clone()
    saved = term.target.clone()
    other = (term.target + 1) % len(chords.names)
    term.target[:] = other
    term.version += 1
    after = mdp.contact_state(env)['chord_ok'].clone()
    term.target[:] = saved
    term.version += 1
    check('2 target change inside a step changes the verdict', bool(before.all() and not after.any()),
          f'ok before {int(before.sum())}/{env.num_envs}, after switching target {int(after.sum())}/{env.num_envs}')

    # Dirty every env's history, then restart half of them inside an env step.
    term.period_unwanted[:] = True
    mdp._substeps(env)['unwanted'][:] = 1.
    half = torch.arange(0, env.num_envs, 2, device=device)
    env.episode_length_buf[half] = env.max_episode_length      # time out on the next step
    env.step(hold)
    rest = torch.arange(1, env.num_envs, 2, device=device)
    clean_restart = not term.period_unwanted[half].any() and bool((term._steps[half] == 0).all())
    check('3 restarted envs start with clean history', bool(clean_restart) and bool(term.period_unwanted[rest].all()),
          f'restarted flagged {int(term.period_unwanted[half].sum())}, others still flagged {int(term.period_unwanted[rest].sum())}/{len(rest)}')

    for _ in range(5):
        env.step(hold)
    term.period_unwanted[:] = False
    env.step(hold)
    quiet = not term.period_unwanted.any()
    # Pretend a 0.02 N unwanted contact appeared in one substep and was gone by the end of the step.
    original = mdp._measure

    def one_substep(e):
        out = original(e)
        if (e._sim_step_counter - 1) % e.cfg.decimation == 1:
            out['unwanted'] = out['unwanted'] + .02
        return out

    mdp._measure = one_substep
    env.step(hold)
    mdp._measure = original
    check('4 contact inside one substep is counted', bool(quiet and term.period_unwanted.all()),
          f'flagged {int(term.period_unwanted.sum())}/{env.num_envs}')

    def too_many(e):
        out = original(e)
        out['overflow'] = torch.ones_like(out['overflow'])
        return out

    mdp._measure = too_many
    env.step(hold)
    state = mdp.contact_state(env)
    mdp._measure = original
    check('5 sensor overflow is reported and fails the chord', bool(state['overflow'].all() and not state['chord_ok'].any()))

    # 6. A hidden shift moves the ukulele (and its strings) but not what the policy observes.
    seen_before = mdp.pad_positions(env, observed=True).clone()
    true_before = mdp.pad_positions(env).clone()
    shift = torch.tensor([0., .002, 0.], device=device)
    mdp.set_instrument_shift(env, shift)
    env.sim.forward()
    seen_after, true_after = mdp.pad_positions(env, observed=True), mdp.pad_positions(env)
    moved = float((true_before - true_after - shift).abs().max())
    hidden = float((seen_after - seen_before).abs().max())
    mdp.set_instrument_shift(env, torch.zeros(3, device=device))
    check('6 hidden instrument shift', moved < 1e-5 and hidden < 1e-5,
          f'true frame off by {moved * 1000:.4f} mm, observed frame moved {hidden * 1000:.4f} mm')

    # 7. v3-timing: the deadline counts down with time and the strum reward follows the chord after it.
    if 'time_to_strum' in env.observation_manager.active_terms['actor']:
        term.deadline[:] = .1
        term.since_switch[:] = 0.
        before = mdp.time_to_strum(env)[:, 0].clone()
        for _ in range(10):
            env.step(hold)
        after = mdp.time_to_strum(env)[:, 0]
        drop = float((before - after).mean())
        cue = mdp.on_cue(env)
        right = mdp.contact_state(env)['chord_ok']
        check('7 strum deadline', abs(drop - 2. * 10 * env.step_dt) < 1e-4 and bool((cue == 2. * right.float() - 1.).all()),
              f'countdown {drop / 2:.3f} s over {10 * env.step_dt:.3f} s, reward +1 on {int((cue > 0).sum())}/{env.num_envs} held chords')

    env.close()
    print('SELF-CHECK', 'FAILED: ' + ', '.join(failures) if failures else 'PASSED', f'({device})')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
