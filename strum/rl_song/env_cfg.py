"""Both hands in one scene, each driven by its own trained policy, playing a song (compositional level 5).

The fretting hand ('hand') and the strumming hand ('right_hand') are the entities of their own tasks, unchanged, on
the strumming task's ukulele (its strings also touch the strumming fingers). Each policy gets exactly the observations
it was trained with, as its own observation group ('fret', 'strum'). Physics runs at 2 ms, as strumming needs; the
strumming policy acts every 10 ms as in training and the fretting policy every 20 ms, as in training (its action is
held in between; set SongFretAction.hold). Evaluation only: no rewards.

A note's pitch is the fret its string sounds at that instant under the sound rule, from the fretting hand's contacts
only (the strumming fingers touch the strings past every fret by design).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.envs import mdp as base_mdp

from ..rl import mdp as fret_mdp
from ..rl.env_cfg import SOUND_SENSORS, make_fret_env_cfg
from ..rl_strum import mdp as strum_mdp
from ..rl_strum.env_cfg import make_strum_env_cfg
from ..sound_rule import stopped
from .song import Song

KINDS = {'D': strum_mdp.DOWN, 'U': strum_mdp.UP, 'M': strum_mdp.MUTE}


@dataclass(kw_only=True)
class SongFretActionCfg(fret_mdp.FretActionCfg):
    def build(self, env):
        return SongFretAction(self, env)


class SongFretAction(fret_mdp.FretAction):
    hold = False
    """While True, new actions are ignored: the previous target stays (the fretting policy decides every 20 ms)."""

    def process_actions(self, actions: torch.Tensor) -> None:
        if not self.hold:
            super().process_actions(actions)


@dataclass(kw_only=True)
class SongChordCfg(fret_mdp.ChordCommandCfg):
    song: Song | None = None
    split: str = 'all'
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    def build(self, env):
        return SongChord(self, env)


class SongChord(fret_mdp.ChordCommand):
    """The fretting target follows the song: each chord from its switch time (song.switches)."""

    def __init__(self, cfg: SongChordCfg, env):
        super().__init__(cfg, env)
        names = self.chords.names
        self.switch_t = torch.tensor([t for t, _ in cfg.song.switches], device=self.device)
        self.switch_c = torch.tensor([names.index(c) for _, c in cfg.song.switches], device=self.device)
        self.next_switch = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Fretting policies trained with the timing input (v3-timing, v4+timing) are told the time to the next strum.
        # Each chord's deadline: from its switch to the first stroke at or after it (1000 s if none, as in training
        # without a deadline).
        strokes = sorted(t for t, kind, _ in cfg.song.strokes if kind in ('D', 'U'))
        deadlines = []
        for t, _ in cfg.song.switches:
            later = [x for x in strokes if x >= t - 1e-9]
            deadlines.append(later[0] - t if later else 1e3)
        self.switch_deadline = torch.tensor(deadlines, device=self.device)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.version += 1
        fret_mdp._forget_substeps(self._env, env_ids)
        self.source[env_ids] = self.switch_c[0]
        self.target[env_ids] = self.switch_c[0]
        self.next_switch[env_ids] = 1
        self.fresh[env_ids] = False
        self.deadline[env_ids] = self.switch_deadline[0]
        self._clear(env_ids)

    def _clear(self, env_ids):
        self.since_switch[env_ids] = 0.
        self.window_steps[env_ids] = 0.
        self.window_ok[env_ids] = 0.
        self.period_unwanted[env_ids] = False

    def _update_command(self) -> None:
        n = len(self.switch_t)
        t = self._env.episode_length_buf * self._env.step_dt
        due = (self.next_switch < n) & (t >= self.switch_t[self.next_switch.clamp(max=n - 1)])
        if due.any():
            ids = due.nonzero().flatten()
            self.version += 1
            fret_mdp._forget_substeps(self._env, ids)
            self.source[ids] = self.target[ids]
            self.target[ids] = self.switch_c[self.next_switch[ids]]
            self.deadline[ids] = self.switch_deadline[self.next_switch[ids]]
            self.next_switch[ids] += 1
            self._clear(ids)


@dataclass(kw_only=True)
class SongStrokesCfg(strum_mdp.StrokeCommandCfg):
    song: Song | None = None

    def build(self, env):
        return SongStrokes(self, env)


class SongStrokes(strum_mdp.StrokeCommand):
    """The song's strokes; every note is logged with the fret its string sounds then (sound rule, fretting hand)."""

    def __init__(self, cfg: SongStrokesCfg, env):
        super().__init__(cfg, env)
        strokes = cfg.song.strokes
        self._song_time = torch.full((cfg.slots,), 1e9, device=self.device)
        self._song_kind = torch.zeros(cfg.slots, dtype=torch.long, device=self.device)
        self._song_soft = torch.zeros(cfg.slots, dtype=torch.bool, device=self.device)
        self._song_time[:len(strokes)] = torch.tensor([t for t, _, _ in strokes], device=self.device)
        self._song_kind[:len(strokes)] = torch.tensor([KINDS[k] for _, k, _ in strokes], device=self.device)
        self._song_soft[:len(strokes)] = torch.tensor([s for _, _, s in strokes], device=self.device)
        self._edges = torch.tensor(fret_mdp.load_table()['fret_edges'], device=self.device)
        self.fret_now = torch.zeros(self.num_envs, 4, device=self.device)
        self.muted_now = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)

    def _slots(self, env_ids):
        n = len(env_ids)
        return (self._song_time.expand(n, -1), self._song_kind.expand(n, -1), self._song_soft.expand(n, -1))

    def substep(self) -> None:
        env = self._env
        origin = env.scene['ukulele'].data.root_link_pos_w[:, None]
        force, x = [], []
        for name in SOUND_SENSORS:
            data = env.scene[name].data
            force.append(data.force[..., 0].abs() * (data.found > 0))
            x.append((data.pos - origin)[..., 0])
        fret, muted = stopped(torch.stack(force, dim=1), torch.stack(x, dim=1), self._edges)
        self.fret_now.copy_(fret)
        self.muted_now.copy_(muted)
        logged = len(self.log) if self.log is not None else 0
        super().substep()
        if self.log is not None and len(self.log) > logged:
            self.log[-1] = self.log[-1] + (fret.cpu(), muted.cpu())


def reset_song(env, env_ids: torch.Tensor) -> None:
    """Fretting hand holding the song's first chord; strumming hand at its start pose."""
    term: SongChord = env.command_manager.get_term('chord')
    first = term.switch_c[0].expand(len(env_ids))
    term.begin_episode(env_ids, first)
    qpos = term.chords.qpos[first]
    env.scene['hand'].write_joint_state_to_sim(qpos, torch.zeros_like(qpos), env_ids=env_ids)
    strum_mdp.reset_hand(env, env_ids)


def make_song_env_cfg(song: Song, fret_variant: str = 'v2', strum_variant: str = 'strum'):
    fret = make_fret_env_cfg(split='all', sound=True, variant=fret_variant)
    strum = make_strum_env_cfg(split='train', variant=strum_variant)
    cfg = fret
    fret_obs = dict(fret.observations['actor'].terms)
    fret_obs['actions'] = ObservationTermCfg(func=base_mdp.last_action, params={'action_name': 'fingers'})
    cfg.observations = {'fret': ObservationGroupCfg(fret_obs, enable_corruption=True),
                        'strum': ObservationGroupCfg(dict(strum.observations['actor'].terms), enable_corruption=True)}
    cfg.scene.sensors = fret.scene.sensors + strum.scene.sensors
    cfg.scene.entities = {'hand': fret.scene.entities['hand'], strum_mdp.HAND: strum.scene.entities[strum_mdp.HAND],
                          'ukulele': strum.scene.entities['ukulele']}
    old = fret.actions['fingers']
    cfg.actions = {'fingers': SongFretActionCfg(entity_name='hand', residual=old.residual, arm=old.arm),
                   'strum': strum.actions['strum']}
    slots = len(song.strokes) + 8
    cfg.commands = {'chord': SongChordCfg(song=song),
                    'strokes': SongStrokesCfg(song=song, slots=slots, end_margin_s=0.)}
    cfg.events = {'reset_song': EventTermCfg(func=reset_song, mode='reset')}
    cfg.rewards = {}
    cfg.metrics = {**fret.metrics, **strum.metrics}
    cfg.terminations = {'time_out': TerminationTermCfg(func=base_mdp.time_out, time_out=True),
                        'nan': TerminationTermCfg(func=base_mdp.nan_detection)}
    cfg.sim = strum.sim
    cfg.sim.nconmax, cfg.sim.njmax = 256, 1024
    cfg.decimation = strum.decimation
    cfg.episode_length_s = song.end_s + .5
    cfg.viewer = strum.viewer
    return cfg
