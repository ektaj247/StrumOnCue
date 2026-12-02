"""Play a song with both hands in one scene and score it (compositional level 5).

Each hand is either a trained policy (a checkpoint) or its scripted stand-in:
  * fretting 'scripted': every 20 ms, the target chord's calibrated finger command (arm placement scripted, as in
    the RL task), switching at the song's switch times;
  * strumming 'scripted': the scripted contact strummer replayed through the strumming actions, as in its self-check.
Scripted + scripted checks the scene, the conductor and the scoring; then each learned hand is swapped in alone, then
both.

Scores, per rollout (copies differ by observation noise):
  * rhythm F1: notes at the right string, direction and time, pitch ignored (the strumming skill);
  * chord at stroke: share of strokes during which the target chord sounds right (sound rule, fretting hand only);
  * song F1: right string, pitch, direction and time (both hands together);
  * ready margin per chord change: from the moment the new chord sounds right and stays right to the next stroke.

    python scripts/rl_song.py riptide --fret <model.pt|scripted> --strum <model.pt|scripted> --output <folder>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'experiments/hand_pose'))

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

import strum.strumming as strumming  # noqa: E402
from strum.rl_song.env_cfg import make_song_env_cfg  # noqa: E402
from strum.rl_song.song import compile_song  # noqa: E402
from strum.rl_strum import mdp as strum_mdp  # noqa: E402
from strum.rl_strum.scene import META  # noqa: E402
from strum.ukulele import OPEN_MIDI, STRING_NAMES  # noqa: E402


def load_actor(path, device):
    """The deterministic actor of an rsl-rl checkpoint: observation normalizer, then the MLP (ELU)."""
    sd = torch.load(path, map_location=device, weights_only=False)['actor_state_dict']
    idx = sorted({int(k.split('.')[1]) for k in sd if k.startswith('mlp.')})
    layers = []
    for i, j in enumerate(idx):
        w, b = sd[f'mlp.{j}.weight'], sd[f'mlp.{j}.bias']
        lin = torch.nn.Linear(w.shape[1], w.shape[0]).to(device)
        lin.weight.data.copy_(w)
        lin.bias.data.copy_(b)
        layers += [lin] + ([torch.nn.ELU()] if i < len(idx) - 1 else [])
    net = torch.nn.Sequential(*layers).eval()
    mean, std = sd['obs_normalizer._mean'], sd['obs_normalizer._std']
    n_in, n_out = sd[f'mlp.{idx[0]}.weight'].shape[1], sd[f'mlp.{idx[-1]}.weight'].shape[0]
    return lambda obs: net((obs - mean) / (std + 1e-2)), n_out, n_in


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('song')
    a.add_argument('--fret', default='scripted')
    a.add_argument('--strum', default='scripted')
    a.add_argument('--fret-variant', default='v2')
    a.add_argument('--strum-variant', default='strum')
    a.add_argument('--cycles', type=int, default=None, help='pattern cycles to play (default: the whole form)')
    a.add_argument('--bpm', type=float, default=None)
    a.add_argument('--rollouts', type=int, default=16)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a.add_argument('--output', type=Path, required=True)
    args = a.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dev = args.device

    song = compile_song(args.song, args.cycles, args.bpm)
    cfg = make_song_env_cfg(song, args.fret_variant, args.strum_variant)
    cfg.scene.num_envs = args.rollouts
    cfg.seed = args.seed
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    fret_act, strum_act = env.action_manager.get_term('fingers'), env.action_manager.get_term('strum')
    chord_term, strokes = env.command_manager.get_term('chord'), env.command_manager.get_term('strokes')
    obs, _ = env.reset()
    strokes.log = []

    if args.fret == 'scripted':
        fret_policy = lambda o: fret_act.to_action(fret_act._calibrated())
    else:
        fret_policy, n_out, n_in = load_actor(args.fret, dev)
        assert (n_in, n_out) == (obs['fret'].shape[1], fret_act.action_dim), (n_in, n_out, obs['fret'].shape)
    if args.strum == 'scripted':
        import rl_strum_selfcheck as replay
        events = [(t, k) for t, k, _ in song.strokes]
        _, _, player = replay.scripted(events, [t for t, _, s in song.strokes if s])
        swing_col = strum_mdp.ACTION_JOINTS.index('right_swing')
        z_col = strum_mdp.ACTION_JOINTS.index('right_stage_z')
        kv_kp = META['swing_kv'] / META['swing_kp']

        def strum_policy(o, k):
            t = k * env.step_dt + 3 * env.physics_dt + replay.ADVANCE
            targets = strum_act._offset.repeat(env.num_envs, 1)
            y, z = player.plan(t)
            y2, _ = player.plan(t + 1e-3)
            q, q2 = player.angle_for(y), player.angle_for(y2)
            targets[:, swing_col] = q + kv_kp * (q2 - q) / 1e-3
            targets[:, z_col] = player.stage_home[2] + z
            return strum_act.to_action(targets).clamp(-1., 1.)
    else:
        actor, n_out, n_in = load_actor(args.strum, dev)
        assert (n_in, n_out) == (obs['strum'].shape[1], strum_act.action_dim), (n_in, n_out, obs['strum'].shape)
        strum_policy = lambda o, k: actor(o)

    steps = env.max_episode_length - 2
    fret_hist = np.zeros((steps, env.num_envs, 4))
    muted_hist = np.zeros((steps, env.num_envs, 4), dtype=bool)
    fret_a = torch.zeros(env.num_envs, fret_act.action_dim, device=dev)
    with torch.inference_mode():
        for k in range(steps):
            fret_act.hold = k % 2 == 1                     # the fretting policy decides every 20 ms
            if not fret_act.hold:
                fret_a = fret_policy(obs['fret'])
            obs, _, _, _, _ = env.step(torch.cat([fret_a, strum_policy(obs['strum'], k)], dim=1))
            fret_hist[k] = strokes.fret_now.cpu().numpy()
            muted_hist[k] = strokes.muted_now.cpu().numpy()

    table = chord_term.chords.table
    frets = {n: np.array(c['frets']) for n, c in table['chords'].items()}
    step_dt = env.step_dt
    at = lambda t: min(max(int(round(t / step_dt)) - 1, 0), steps - 1)     # history index at episode time t
    sounds = lambda k, chord: (fret_hist[k] == frets[chord]) & ~muted_hist[k]  # [envs, strings]

    rollouts = []
    for i in range(env.num_envs):
        played = []
        for entry in strokes.log:
            t, new, direction, _, fret, muted = entry
            for s in range(4):
                if new[i, s]:
                    pitch = None if muted[i, s] else OPEN_MIDI[s] + int(fret[i, s])
                    played.append({'string': STRING_NAMES[s], 'pitch': pitch, 'onset_s': float(t[i]),
                                   'direction': 'D' if direction[i] == strum_mdp.DOWN else 'U'})
        notes = strumming.score(song.expected, played)
        flat = lambda xs: [x | {'pitch': 0} for x in xs]
        rhythm = strumming.score(flat(song.expected), flat(played))
        chord_ok = [bool(sounds(at(t + META['sweep_s'] / 2), song.chord_at(t))[i].all())
                    for t, kind, _ in song.strokes if kind != 'M']
        rollouts.append({'song_f1': notes['f1'], 'rhythm_f1': rhythm['f1'], 'chord_at_stroke': float(np.mean(chord_ok)),
                         'onset_error_ms': notes['matched_mean_absolute_onset_error_ms']})

    changes = []
    for src, dst, t_sw, t_next in song.windows():
        k0, k1 = at(t_sw), at(t_next)
        ok = np.stack([sounds(k, dst).all(-1) for k in range(k0, k1 + 1)])     # [steps, envs]
        margins = []
        for i in range(env.num_envs):
            bad = np.nonzero(~ok[:, i])[0]
            ready = 0 if not len(bad) else bad[-1] + 1             # steps after the switch
            margins.append((k1 - k0 - ready) * step_dt if ready <= k1 - k0 else float('nan'))
        changes.append({'from': src, 'to': dst, 'window_ms': round(1000 * (t_next - t_sw)),
                        'ready_margin_ms_median': float(np.nanmedian(margins) * 1000) if not np.all(np.isnan(margins)) else None,
                        'on_cue': float(np.mean(~np.isnan(margins)))})

    keys = ('song_f1', 'rhythm_f1', 'chord_at_stroke')
    summary = {'song': args.song, 'bpm': song.bpm, 'cycles': args.cycles, 'fret': args.fret, 'strum': args.strum,
               'fret_variant': args.fret_variant, 'strum_variant': args.strum_variant, 'rollouts': env.num_envs,
               **{k: float(np.mean([r[k] for r in rollouts])) for k in keys},
               **{k + '_min': float(np.min([r[k] for r in rollouts])) for k in keys},
               'changes_on_cue': float(np.mean([c['on_cue'] for c in changes])) if changes else None,
               'changes': changes, 'per_rollout': rollouts}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('changes', 'per_rollout')}, indent=1))
    for c in changes:
        print(c)


if __name__ == '__main__':
    main()
