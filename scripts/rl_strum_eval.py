"""Score a trained strumming policy on every (pattern, tempo) pair of one split.

Each rollout is one 6 s episode of the pair, starting after a random lead-in of 0.3 to 0.8 s. Notes come from contact
(strum.rl_strum.mdp); a note within 50 ms of an expected note of the same string and direction is a hit, as in
strum.strumming.score. Per pair: note F1 pooled over its rollouts, hit and extra rates, mutes landed, mean onset
error of hits, and soft-to-firm loudness (mean peak press of soft-stroke hits over firm-stroke hits). A rollout that
ends early (simulation failure) scores its notes so far and is counted.

    python scripts/rl_strum_eval.py --checkpoint <model_N.pt> --split dev --output <folder>
    python scripts/rl_strum_eval.py --checkpoint <model_N.pt> --split dev --variant strum-shift --shift-mm 0 0 1 ...

Splits: train, dev, heldout-pair, heldout-tempo. dev may be scored as often as needed; the two held-out splits once,
after the setup is frozen.
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402

from strum.rl_strum import mdp  # noqa: E402
from strum.rl_strum.env_cfg import make_strum_env_cfg, strum_ppo_cfg  # noqa: E402
from strum.strum_patterns import SPLITS, combos  # noqa: E402


def bootstrap(values, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--variant', default='strum', help='condition the policy was trained in (env_cfg.VARIANTS)')
    parser.add_argument('--shift-mm', type=float, nargs=3, default=(0., 0., 0.), metavar=('X', 'Y', 'Z'),
                        help='move the ukulele without telling the policy: along the strings, across, off the fretboard')
    parser.add_argument('--rollouts', type=int, default=64, help='rollouts per pair')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output', type=Path, required=True, help='folder for results.csv and summary.json')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    todo = combos(a.split)
    cfg = make_strum_env_cfg(split=a.split, variant=a.variant)
    cfg.terminations.pop('off_path', None)          # strum-v2 training-only early stop
    cfg.events.pop('instrument_shift', None)      # shifts here come only from --shift-mm
    cfg.commands['strokes'].lead_in_s = (.3, .8)
    cfg.events['reset_hand'].params['noise'] = 0.
    cfg.seed = a.seed
    cfg.scene.num_envs = len(todo) * a.rollouts
    agent = strum_ppo_cfg()
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=a.device), clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(env, asdict(agent), device=a.device)
    runner.load(str(a.checkpoint), load_cfg={'actor': True}, strict=True, map_location=a.device)
    policy = runner.get_inference_policy(device=a.device)
    base = env.unwrapped
    term = mdp._command(base)
    pair = torch.arange(base.num_envs, device=a.device) // a.rollouts
    term.assign(pair)
    obs, _ = env.reset()
    if any(a.shift_mm):
        mdp.set_instrument_shift(base, torch.tensor(a.shift_mm, device=a.device) / 1000.)
        obs = env.get_observations()
    steps = base.max_episode_length - 2                    # stop before the time-out reset
    ended = torch.zeros(base.num_envs, dtype=torch.bool, device=a.device)
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = env.step(policy(obs))
            ended |= dones.bool()
    # Counts of rollouts that ended early were reset with them; those rollouts score zero hits.
    c = {k: v.cpu().numpy() for k, v in term.counts.items()}
    ended = ended.cpu().numpy()
    if ended.any():
        for k in c:
            if k != 'expected':
                c[k][ended] = 0.
    rows, per_pair_f1 = [], []
    for i, (pattern, bpm) in enumerate(todo):
        r = slice(i * a.rollouts, (i + 1) * a.rollouts)
        s = {k: float(v[r].sum()) for k, v in c.items()}
        f1 = 2 * s['hits'] / max(s['expected'] + s['hits'] + s['extras'], 1.)
        rollout_f1 = 2 * c['hits'][r] / np.maximum(c['expected'][r] + c['hits'][r] + c['extras'][r], 1.)
        per_pair_f1.append(f1)
        rows.append({
            'pattern': pattern, 'bpm': bpm, 'note_f1': round(f1, 4),
            'rollout_f1_min': round(float(rollout_f1.min()), 4),
            'hit_rate': round(s['hits'] / max(s['expected'], 1.), 4),
            'extra_rate': round(s['extras'] / max(s['hits'] + s['extras'], 1.), 4),
            'mutes': f"{int(s['mutes_ok'])}/{int(s['mutes'])}",
            'onset_error_ms': round(1000 * s['onset_err'] / max(s['hits'], 1.), 1),
            'soft_to_firm': round((s['soft_N'] / s['soft']) / (s['firm_N'] / s['firm']), 3)
            if s['soft'] and s['firm'] else None,
            'ended_early': int(ended[r].sum()),
        })
    with open(a.output / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = {k: float(v.sum()) for k, v in c.items()}
    summary = {
        'checkpoint': str(a.checkpoint), 'split': a.split, 'variant': a.variant, 'shift_mm': list(a.shift_mm), 'pairs': len(todo), 'rollouts_per_pair': a.rollouts,
        'note_f1': 2 * tot['hits'] / max(tot['expected'] + tot['hits'] + tot['extras'], 1.),
        'note_f1_mean_over_pairs': float(np.mean(per_pair_f1)),
        'note_f1_pairs_95ci': bootstrap(per_pair_f1) if len(todo) > 1 else None,
        'hit_rate': tot['hits'] / max(tot['expected'], 1.),
        'extra_rate': tot['extras'] / max(tot['hits'] + tot['extras'], 1.),
        'mute_success': tot['mutes_ok'] / tot['mutes'] if tot['mutes'] else None,
        'onset_error_ms': 1000 * tot['onset_err'] / max(tot['hits'], 1.),
        'soft_to_firm': (tot['soft_N'] / tot['soft']) / (tot['firm_N'] / tot['firm']) if tot['soft'] and tot['firm'] else None,
        'ended_early': int(ended.sum()),
    }
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for row in rows:
        print(row)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
