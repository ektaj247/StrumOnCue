"""Continue a trained fretting policy in a variant with more observations (e.g. v3-touch -> v3-touch+timing).

Copies every weight of the old checkpoint into the new network; the first layer gets zero weights for the new inputs,
so the new policy starts out acting exactly as the old one, and the normalizer starts them at mean 0, variance 1.
Writes a full checkpoint (fresh optimizer, the old iteration count) into a new run folder that training can resume:

    python scripts/rl_add_inputs.py --checkpoint logs/rsl_rl/strum_fret/<run>/model_2999.pt \\
        --from-variant v3-touch --to-variant v3-touch+timing --run-name v3-touch+timing-s42
    # then: sbatch --export=ALL,VARIANT=v3-touch+timing,RESUME_RUN=<printed folder>,RESUME_CHECKPOINT=model_2999.pt,...
"""
import argparse
import datetime
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402

import strum.rl  # noqa: E402,F401
from strum.rl.env_cfg import fret_ppo_cfg, make_fret_env_cfg  # noqa: E402


def layout(env, group):
    """[(term name, width)] of an observation group, in order."""
    om = env.observation_manager
    return list(zip(om.active_terms[group], [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim[group]]))


def columns(old, new):
    """For each old input column, its position in the new input; and the new columns that have no old one."""
    start, at = 0, {}
    for name, width in new:
        at[name] = (start, width)
        start += width
    mapping = []
    for name, width in old:
        s, w = at[name]
        assert w == width, f'{name}: width {width} -> {w}'
        mapping += list(range(s, s + w))
    return mapping, start


def widen(sd, mapping, width):
    sd = dict(sd)
    w = sd['mlp.0.weight']
    new_w = torch.zeros(w.shape[0], width, dtype=w.dtype)
    new_w[:, mapping] = w
    sd['mlp.0.weight'] = new_w
    for key, fill in (('obs_normalizer._mean', 0.), ('obs_normalizer._var', 1.), ('obs_normalizer._std', 1.)):
        v = sd[key]
        new_v = torch.full((1, width), fill, dtype=v.dtype)
        new_v[:, mapping] = v
        sd[key] = new_v
    return sd


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--checkpoint', type=Path, required=True)
    a.add_argument('--from-variant', required=True)
    a.add_argument('--to-variant', required=True)
    a.add_argument('--run-name', required=True)
    a.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = a.parse_args()

    def build(variant):
        cfg = make_fret_env_cfg(variant=variant)
        cfg.events.pop('instrument_shift', None)
        cfg.scene.num_envs = 1
        return ManagerBasedRlEnv(cfg=cfg, device=args.device)

    old_env = build(args.from_variant)
    old = {g: layout(old_env, g) for g in ('actor', 'critic')}
    old_env.close()
    new_env = build(args.to_variant)
    new = {g: layout(new_env, g) for g in ('actor', 'critic')}
    for g in ('actor', 'critic'):
        added = [n for n, _ in new[g] if n not in dict(old[g])]
        print(f'{g}: {sum(w for _, w in old[g])} -> {sum(w for _, w in new[g])} inputs, new terms {added}')

    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    actor = widen(ckpt['actor_state_dict'], *columns(old['actor'], new['actor']))
    critic = widen(ckpt['critic_state_dict'], *columns(old['critic'], new['critic']))

    agent = fret_ppo_cfg()
    runner = MjlabOnPolicyRunner(RslRlVecEnvWrapper(new_env, clip_actions=agent.clip_actions), asdict(agent),
                                 device=args.device)
    runner.alg._raw_actor.load_state_dict({k: v.to(args.device) for k, v in actor.items()}, strict=True)
    runner.alg._raw_critic.load_state_dict({k: v.to(args.device) for k, v in critic.items()}, strict=True)
    runner.current_learning_iteration = int(ckpt.get('iter', 0))
    stamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    # No '+' in the folder name: resuming finds the run folder by regular expression.
    folder = ROOT / 'logs/rsl_rl/strum_fret' / f"{stamp}_{args.run_name.replace('+', '_')}-start"
    folder.mkdir(parents=True)
    path = folder / f"model_{runner.current_learning_iteration}.pt"
    saved = runner.alg.save()                          # as MjlabOnPolicyRunner.save, without the training logger
    saved['iter'] = runner.current_learning_iteration
    saved['infos'] = {'env_state': {'common_step_counter': 0}}
    torch.save(saved, path)
    print('Saved', path.relative_to(ROOT))
    print(f'RESUME_RUN={folder.name} RESUME_CHECKPOINT={path.name}')


if __name__ == '__main__':
    main()
