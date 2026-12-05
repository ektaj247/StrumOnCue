"""MDP terms for strumming RL: play a strum pattern at a tempo with the right hand, strings open.

One episode: a (pattern, tempo) pair from the split, starting after a short lead-in. Each slot of the pattern is a
firm or soft down/up stroke, a mute, or a rest. The policy sees its joint state, the strum point, how hard each string
is pressed, and the next strokes (time until each, kind, soft). Notes come from contact, as in the scripted contact
strummer (experiments/hand_pose/strum_contact.py): a string is plucked when a finger part that pressed it with at
least ON_N lets go while the hand sweeps across the strings; presses of one string closer than MERGE_S are one note.
A stroke expects one note per string, at the moment the sweep crosses it; a note within TOLERANCE of an expected
note of the same string and direction is a hit (strum.strumming.score). A mute counts when every string carries
at least ON_N during its hold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from ..rl.mdp import instrument_shift, random_instrument_shift, set_instrument_shift  # noqa: F401  (shared)
from ..strum_patterns import PATTERNS, combos
from .scene import META, START_TARGETS, SWING, TIP_Z

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

STRINGS = 'GCEA'
STRING_SENSORS = tuple(f'strum_string_{s}' for s in STRINGS)
BODY_SENSORS = ('strum_neck', 'strum_body')
ON_N, MERGE_S = META['press_on_N'], META['merge_s']
SWEEP, MUTE_HOLD = META['sweep_s'], META['mute_hold_s']
LATERAL = .05               # m/s: a release slower than this is a lift-off (end of a mute), not a pluck
TOLERANCE = .05             # s, as strum.strumming.score
SLOTS = 32                  # slots kept per episode (6 s at 138 BPM is 28)
NEAR_WINDOW, NEAR_STD = .15, .06   # s; strum-v2 shaping: partial credit for a pluck this close to an expected note
NONE, DOWN, UP, MUTE = 0, 1, 2, 3
SHARES = torch.tensor(META['shares'])
TIP = 'right_strum_tip'
HAND = 'right_hand'           # entity name; the fretting hand is 'hand', so both fit in one scene
# The scripted strummer's motion (experiments/hand_pose/strum_patterns.py), for the reference motion.
LIFT, LAND, RETURN_MAX = .008, .025, .25
ADVANCE = .014              # s its commands run ahead of its plan (cancels the swing's lag)
COMMAND_DELAY = 3           # physics steps from a policy step's start to the middle of the 5 its command holds for

# The policy's joints and how far an action of ±1 moves each target from the scene's neutral pose.
FINGER_JOINTS = tuple(f'strum_rh_{f}J{j}' for f in ('FF', 'MF', 'RF', 'LF') for j in (4, 3))
ACTION_JOINTS = ('right_stage_x', 'right_stage_y', 'right_stage_z', 'right_swing',
                 'strum_rh_WRJ1', 'strum_rh_WRJ2') + FINGER_JOINTS
ACTION_TENDONS = tuple(f'strum_rh_{f}J0' for f in ('FF', 'MF', 'RF', 'LF'))
ACTION_SCALE = {'right_stage_x': .01, 'right_stage_y': .01, 'right_stage_z': .012, 'right_swing': .4,
                'strum_rh_WRJ1': .3, 'strum_rh_WRJ2': .3, 'J4': .3, 'J3': .4, 'J0': .6}
HELD = tuple(t for t in START_TARGETS if t not in ACTION_JOINTS + ACTION_TENDONS)   # thumb, LFJ5
# strum-residual: every action is a small correction (to the scripted swing and height, to the neutral pose for the
# rest), so an untrained policy already plays like the scripted strummer.
RESIDUAL_SCALE = {'right_stage_x': .002, 'right_stage_y': .002, 'right_stage_z': .002, 'right_swing': .05,
                  'strum_rh_WRJ1': .05, 'strum_rh_WRJ2': .05, 'J4': .1, 'J3': .1, 'J0': .1}


def _scale(name, table=ACTION_SCALE):
    return table.get(name) or table[name[-2:]]


##
# Actions.
##


@dataclass(kw_only=True)
class StrumActionCfg(ActionTermCfg):
    """Position targets: stage x, y, z, the swing hinge, wrist, and the four fingers (J4, J3, coupled J0).

    An action of 0 holds the scene's neutral pose (stage home, fingers curled) with the swing in the middle of the
    strings; ±1 moves each target by ACTION_SCALE (the swing: ±0.4 rad). Thumb and LFJ5 hold their neutral command.

    The swing servo responds in about kv/kp = 50 ms, as long as a whole stroke, so like the scripted strummer the
    swing command leads its target by kv/kp times the target's rate of change (velocity feed-forward, part of the
    low-level controller): the policy says where the swing should be, the controller makes it get there in time.
    Without it, a policy learned to follow the strokes between them but lagged 35 mm behind every sweep.

    residual (strum-residual): the swing and stage-height targets are the scripted strummer's command for the
    upcoming strokes (its plan, ADVANCE ahead) plus a correction; every other target is the neutral pose plus a
    correction. Corrections are at most RESIDUAL_SCALE (swing 0.05 rad, about 12 mm at the strings; stage 2 mm).
    With zero correction it plays as the scripted strummer."""
    ema_alpha: float = 1.
    residual: bool = False

    def build(self, env: ManagerBasedRlEnv) -> 'StrumAction':
        return StrumAction(self, env)


class StrumAction(ActionTerm):
    cfg: StrumActionCfg

    def __init__(self, cfg: StrumActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        hand = self._entity
        t = lambda xs: torch.tensor(xs, device=self.device, dtype=torch.float)
        self._joint_ids = torch.tensor(hand.find_joints(ACTION_JOINTS, preserve_order=True)[0], device=self.device)
        self._tendon_ids = torch.tensor(hand.find_tendons(ACTION_TENDONS, preserve_order=True)[0], device=self.device)
        self._held_ids = torch.tensor(hand.find_joints(HELD, preserve_order=True)[0], device=self.device)
        names = ACTION_JOINTS + ACTION_TENDONS
        self._offset = t([0. if n == 'right_swing' else START_TARGETS[n] for n in names])
        self._scale = t([_scale(n) for n in names])
        self._held = t([START_TARGETS[n] for n in HELD])
        self._raw = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._target = self._offset.repeat(self.num_envs, 1)
        self._swing = ACTION_JOINTS.index('right_swing')
        self._z = ACTION_JOINTS.index('right_stage_z')
        if cfg.residual:
            self._scale = t([_scale(n, RESIDUAL_SCALE) for n in names])
        self._kv_kp = META['swing_kv'] / META['swing_kp']
        self._lead = torch.zeros(self.num_envs, device=self.device)

    @property
    def action_dim(self) -> int:
        return len(ACTION_JOINTS) + len(ACTION_TENDONS)

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw

    def _base(self) -> torch.Tensor:
        """Targets an action of 0 gives: the neutral pose, or with residual the scripted swing and height command."""
        base = self._offset.repeat(self.num_envs, 1)
        if self.cfg.residual:
            term = self._env.command_manager.get_term('strokes')
            t = term.episode_time() + COMMAND_DELAY * self._env.physics_dt + ADVANCE
            y, z = reference(term, t)
            base[:, self._swing] = swing_angle(y)
            base[:, self._z] = self._offset[self._z] + z
        return base

    def to_action(self, targets: torch.Tensor) -> torch.Tensor:
        """Inverse of the action map (the scripted replay in the self-check)."""
        return (targets - self._base()) / self._scale

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw[:] = actions
        before = self._target[:, self._swing].clone()
        wanted = self._base() + self._scale * actions.clamp(-1., 1.)
        self._target[:] = self.cfg.ema_alpha * wanted + (1. - self.cfg.ema_alpha) * self._target
        self._lead.copy_(self._kv_kp * (self._target[:, self._swing] - before) / self._env.step_dt)

    def apply_actions(self) -> None:
        n = len(ACTION_JOINTS)
        command = self._target[:, :n].clone()
        command[:, self._swing] += self._lead
        self._entity.set_joint_position_target(command, joint_ids=self._joint_ids)
        self._entity.set_tendon_len_target(self._target[:, n:], tendon_ids=self._tendon_ids)
        self._entity.set_joint_position_target(self._held.expand(self.num_envs, -1), joint_ids=self._held_ids)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.
        self._lead[env_ids] = 0.
        self._target[env_ids] = self._offset
        self._target[env_ids, ACTION_JOINTS.index('right_swing')] = META['hinge_top']


##
# Command: the pattern to play, and note bookkeeping.
##


@dataclass(kw_only=True)
class StrokeCommandCfg(CommandTermCfg):
    split: str = 'train'
    lead_in_s: tuple[float, float] = (.5, .5)
    """Time from the episode start to the first slot (sampled per episode in training)."""
    end_margin_s: float = .4
    """No slot within this long of the episode end, so every expected note is judged before the reset."""
    look_ahead: int = 4
    """Upcoming strokes the policy sees."""
    slots: int = SLOTS
    """Slots kept per episode."""
    resampling_time_range: tuple[float, float] = (1e9, 1e9)

    def build(self, env: ManagerBasedRlEnv) -> 'StrokeCommand':
        return StrokeCommand(self, env)


class StrokeCommand(CommandTerm):
    """Per env: the episode's slots (time, kind, soft), expected note onsets per string, and what was played."""
    cfg: StrokeCommandCfg

    def __init__(self, cfg: StrokeCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.combos = combos(cfg.split)
        width = max(len(p) for p in PATTERNS.values())
        code = {'D': DOWN, 'U': UP, 'd': DOWN, 'u': UP, 'm': MUTE, '.': NONE}
        self._kinds = torch.zeros(len(self.combos), width, dtype=torch.long, device=self.device)
        self._soft = torch.zeros(len(self.combos), width, dtype=torch.bool, device=self.device)
        self._length = torch.zeros(len(self.combos), dtype=torch.long, device=self.device)
        self._slot = torch.zeros(len(self.combos), device=self.device)
        for c, (p, bpm) in enumerate(self.combos):
            pattern = PATTERNS[p]
            self._kinds[c, :len(pattern)] = torch.tensor([code[ch] for ch in pattern], device=self.device)
            self._soft[c, :len(pattern)] = torch.tensor([ch in 'du' for ch in pattern], device=self.device)
            self._length[c] = len(pattern)
            self._slot[c] = 60. / bpm / 2.
        self.shares = SHARES.to(self.device)
        self.forced = None
        n, k = self.num_envs, cfg.slots
        z = lambda *shape, dtype=torch.float: torch.zeros(n, *shape, device=self.device, dtype=dtype)
        self.combo = z(dtype=torch.long)
        self.time, self.kind, self.soft = z(k), z(k, dtype=torch.long), z(k, dtype=torch.bool)
        self.onset = z(k, 4)                         # expected note onsets; inf where no stroke
        self.matched, self.judged = z(k, 4, dtype=torch.bool), z(k, 4, dtype=torch.bool)
        self.note_peak = z(k, 4)
        self.mute_max, self.mute_done = z(k, 4), z(k, dtype=torch.bool)
        self.pressing, self.peak = z(12, 4, dtype=torch.bool), z(12, 4)
        self.last_note = z(4)
        self.tip_prev, self.tip_known = z(), z(dtype=torch.bool)
        self.restart_step = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.counts = {name: z() for name in ('hits', 'extras', 'misses', 'expected', 'mutes_ok', 'mutes',
                                              'onset_err', 'firm_N', 'firm', 'soft_N', 'soft')}
        self.step = {name: z() for name in ('hits', 'extras', 'misses', 'mutes_ok', 'mutes_failed', 'timing', 'near')}
        self.tip_vy = z()                             # strum point speed across the strings, last substep (m/s)
        self.string_force = z(4)
        self.log = None                               # set to a list to record every note (evaluation)
        for name in ('note_f1', 'hit_rate', 'extra_rate', 'mute_success', 'onset_error_ms', 'soft_to_firm'):
            self.metrics[name] = z()

    @property
    def command(self) -> torch.Tensor:
        return self.upcoming()

    def assign(self, combo_ids: torch.Tensor) -> None:
        """Fix each env's (pattern, tempo) by index into self.combos (evaluation); applies from the next reset."""
        self.forced = combo_ids.to(self.device)

    def episode_time(self) -> torch.Tensor:
        """Time since this env's reset at the end of the current physics substep (during the decimation loop) or of
        the current env step (after it)."""
        env = self._env
        sub = (env._sim_step_counter - 1) % env.cfg.decimation + 1
        inside = env._sim_step_counter > env.common_step_counter * env.cfg.decimation
        return env.episode_length_buf * env.step_dt + (sub * env.physics_dt if inside else 0.)

    def upcoming(self) -> torch.Tensor:
        """Next look_ahead strokes not yet over: [time until (s, clipped to 2) / 2, down, up, mute, soft] each."""
        t = self.episode_time()[:, None]
        live = (self.kind != NONE) & (self.time + SWEEP > t)
        key = torch.where(live, self.time, torch.full_like(self.time, 1e9))
        times, idx = key.topk(self.cfg.look_ahead, dim=1, largest=False)
        valid = times < 1e8
        kind = torch.where(valid, self.kind.gather(1, idx), 0)
        until = torch.where(valid, (times - t).clamp(-.1, 2.), 2.) / 2.
        onehot = torch.nn.functional.one_hot(kind, 4)[..., 1:].float()
        soft = (self.soft.gather(1, idx) & valid).float()
        return torch.cat([until[..., None], onehot, soft[..., None]], dim=-1).flatten(1)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        times, kind, soft = self._slots(env_ids)
        self.time[env_ids], self.kind[env_ids] = times, kind
        self.soft[env_ids] = soft & (kind != NONE)
        share = torch.where((kind == UP)[..., None], 1. - self.shares, self.shares)
        stroke = (kind == DOWN) | (kind == UP)
        self.onset[env_ids] = torch.where(stroke[..., None], times[..., None] + SWEEP * share, float('inf'))
        for buf in (self.matched, self.judged, self.mute_done, self.pressing, self.tip_known):
            buf[env_ids] = False
        for buf in (self.note_peak, self.mute_max, self.peak, self.string_force, self.tip_vy, *self.counts.values()):
            buf[env_ids] = 0.
        self.last_note[env_ids] = -1.
        self.counts['expected'][env_ids] = 4. * stroke.sum(dim=1)
        self.counts['mutes'][env_ids] = (kind == MUTE).sum(dim=1).float()
        self.restart_step[env_ids] = self._env.common_step_counter

    def _slots(self, env_ids: torch.Tensor):
        """(time, kind, soft) of each slot, [len(env_ids), slots]: a (pattern, tempo) pair of the split."""
        n = len(env_ids)
        if self.forced is not None:
            combo = self.forced[env_ids]
        else:
            combo = torch.randint(len(self.combos), (n,), device=self.device)
        self.combo[env_ids] = combo
        lo, hi = self.cfg.lead_in_s
        start = lo + (hi - lo) * torch.rand(n, device=self.device)
        j = torch.arange(self.cfg.slots, device=self.device)
        times = start[:, None] + j[None] * self._slot[combo][:, None]
        pos = j[None] % self._length[combo][:, None]
        kind = self._kinds[combo[:, None], pos]
        end = self._env.max_episode_length_s - self.cfg.end_margin_s
        kind = torch.where(times < end, kind, NONE)
        return times, kind, self._soft[combo[:, None], pos]

    def substep(self) -> None:
        """Detect notes and judge expected ones after one physics substep (called by the per-substep metric)."""
        env = self._env
        if (env._sim_step_counter - 1) % env.cfg.decimation == 0:
            for buf in self.step.values():
                buf.zero_()
        t = self.episode_time()
        force = torch.stack([_part_forces(env, name) for name in STRING_SENSORS], dim=-1)    # [envs, 12, 4]
        # In place throughout: tensors made here under torch.inference_mode (evaluation) could not be written by
        # the next reset outside it.
        torch.sum(force, dim=1, out=self.string_force)
        tip = tip_position(env)
        dy = torch.where(self.tip_known, tip[:, 1] - self.tip_prev, 0.)
        self.tip_prev.copy_(tip[:, 1])
        self.tip_known.fill_(True)
        self.tip_vy.copy_(dy / env.physics_dt)
        sweeping = dy.abs() / env.physics_dt >= LATERAL
        direction = torch.where(dy > 0, DOWN, UP)

        on = force >= ON_N
        self.peak.copy_(torch.where(on, torch.maximum(self.peak, force), self.peak))
        released = self.pressing & (force < ON_N / 2)
        self.pressing.copy_((self.pressing | on) & ~released)
        peak = (self.peak * released).amax(dim=1)                                            # [envs, 4]
        self.peak.masked_fill_(released, 0.)
        plucked = released.any(dim=1) & sweeping[:, None]
        new = plucked & (t[:, None] - self.last_note >= MERGE_S)
        self.last_note.copy_(torch.where(new, t[:, None], self.last_note))

        # Hits: the first unmatched expected note of the same string and direction within the tolerance.
        cand = ((self.onset - t[:, None, None]).abs() <= TOLERANCE) & ~self.matched & ~self.judged
        cand &= (self.kind == direction[:, None])[..., None] & new[:, None, :]
        hit = cand.any(dim=1)                                                                 # [envs, 4]
        first = cand.float().argmax(dim=1)
        mark = torch.nn.functional.one_hot(first, self.kind.shape[1]).transpose(1, 2).bool() & hit[:, None, :]
        self.matched |= mark
        self.note_peak.copy_(torch.where(mark, peak[:, None, :], self.note_peak))
        err = torch.where(mark, (t[:, None, None] - self.onset).abs(), 0.).sum(dim=(1, 2))
        soft = (mark & self.soft[..., None]).sum(dim=(1, 2)).float()
        hits = hit.sum(dim=1).float()
        extras = (new & ~hit).sum(dim=1).float()
        # strum-v2 shaping: a pluck that is not a hit still earns partial credit if an unmatched expected note of the
        # same string and direction is within NEAR_WINDOW (scoring is unchanged: it is still an extra note).
        dt = t[:, None, None] - self.onset
        near_ok = (self.kind == direction[:, None])[..., None] & ~self.matched & (dt.abs() <= NEAR_WINDOW)
        near = torch.where(near_ok, torch.exp(-(dt.clamp(-1., 1.) / NEAR_STD) ** 2), 0.).amax(dim=1)
        self.step['near'] += (near * (new & ~hit)).sum(dim=1)
        self.step['hits'] += hits
        self.step['extras'] += extras
        self.step['timing'] += torch.where(mark, torch.exp(-((t[:, None, None] - self.onset) / .02) ** 2), 0.).sum(dim=(1, 2))
        self.counts['hits'] += hits
        self.counts['extras'] += extras
        self.counts['onset_err'] += err
        self.counts['soft'] += soft
        self.counts['soft_N'] += (peak[:, None, :] * mark * self.soft[..., None]).sum(dim=(1, 2))
        self.counts['firm'] += hits - soft
        self.counts['firm_N'] += (peak[:, None, :] * mark * ~self.soft[..., None]).sum(dim=(1, 2))

        expired = (self.onset + TOLERANCE < t[:, None, None]) & ~self.matched & ~self.judged
        self.judged |= expired
        misses = expired.sum(dim=(1, 2)).float()
        self.step['misses'] += misses
        self.counts['misses'] += misses

        mute = self.kind == MUTE
        holding = mute & (self.time <= t[:, None]) & (t[:, None] <= self.time + MUTE_HOLD)
        self.mute_max.copy_(torch.where(holding[..., None], torch.maximum(self.mute_max, self.string_force[:, None]),
                                        self.mute_max))
        over = mute & ~self.mute_done & (t[:, None] > self.time + MUTE_HOLD)
        ok = over & (self.mute_max >= ON_N).all(dim=-1)
        self.mute_done |= over
        self.step['mutes_ok'] += ok.sum(dim=1)
        self.step['mutes_failed'] += (over & ~ok).sum(dim=1)
        self.counts['mutes_ok'] += ok.sum(dim=1)

        if self.log is not None and new.any():
            self.log.append((t.cpu(), new.cpu(), direction.cpu(), peak.cpu()))

    def _update_metrics(self) -> None:
        c = self.counts
        played = c['hits'] + c['extras']
        self.metrics['note_f1'][:] = 2 * c['hits'] / (c['expected'] + played).clamp(min=1.)
        self.metrics['hit_rate'][:] = c['hits'] / c['expected'].clamp(min=1.)
        self.metrics['extra_rate'][:] = c['extras'] / played.clamp(min=1.)
        self.metrics['mute_success'][:] = c['mutes_ok'] / c['mutes'].clamp(min=1.)
        self.metrics['onset_error_ms'][:] = 1000. * c['onset_err'] / c['hits'].clamp(min=1.)
        self.metrics['soft_to_firm'][:] = ((c['soft_N'] / c['soft'].clamp(min=1.))
                                           / (c['firm_N'] / c['firm'].clamp(min=1.)).clamp(min=1e-6))

    def _update_command(self) -> None:
        pass


def _part_forces(env: ManagerBasedRlEnv, name: str) -> torch.Tensor:
    data = env.scene[name].data
    return data.force[..., 0].abs() * (data.found > 0)


def tip_position(env: ManagerBasedRlEnv, observed: bool = False) -> torch.Tensor:
    """Strum point in the ukulele frame. observed: relative to where the policy believes the ukulele is, which
    differs from the true frame only under a hidden shift (strum.rl.mdp.set_instrument_shift, shared with fretting);
    rewards and scoring use the true frame."""
    hand = env.scene[HAND]
    if not hasattr(env, '_strum_tip_id'):
        env._strum_tip_id = hand.find_sites(TIP)[0][0]
    origin = env.scene['ukulele'].data.root_link_pos_w
    if observed:
        origin = origin - instrument_shift(env)
    return hand.data.site_pos_w[:, env._strum_tip_id] - origin


def reset_hand(env: ManagerBasedRlEnv, env_ids: torch.Tensor, noise: float = 0.) -> None:
    """Neutral pose, swing at the top (before the G string), as the scripted strummer starts."""
    hand = env.scene[HAND]
    qpos = hand.data.default_joint_pos[env_ids].clone()
    if noise:
        fingers = hand.find_joints('strum_rh_.*')[0]                # not the stage or the swing
        qpos[:, fingers] += noise * (2 * torch.rand(len(env_ids), len(fingers), device=env.device) - 1)
        limits = hand.data.default_joint_pos_limits[env_ids]
        qpos = torch.maximum(torch.minimum(qpos, limits[..., 1]), limits[..., 0])
    hand.write_joint_state_to_sim(qpos, torch.zeros_like(qpos), env_ids=env_ids)


def _command(env: ManagerBasedRlEnv) -> StrokeCommand:
    return env.command_manager.get_term('strokes')


##
# Metrics (per substep: note detection).
##


def substep_notes(env: ManagerBasedRlEnv) -> torch.Tensor:
    term = _command(env)
    term.substep()
    return term.string_force.amax(dim=1)


##
# Observations.
##


def joint_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.scene[HAND].data.joint_pos


def joint_vel(env: ManagerBasedRlEnv, scale: float = .1) -> torch.Tensor:
    return env.scene[HAND].data.joint_vel * scale


def strum_point(env: ManagerBasedRlEnv, scale: float = 20.) -> torch.Tensor:
    """Strum point relative to the middle of the strings at the strum position."""
    tip = tip_position(env, observed=True)
    middle = torch.tensor([META['x'], 0., 0.], device=env.device)
    return (tip - middle) * scale


def strokes(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _command(env).upcoming()


def string_touch(env: ManagerBasedRlEnv, noise: float = .02, gain: float = .2) -> torch.Tensor:
    """How hard each string is pressed (N, 0 to 10; scripted strokes peak at 2 to 7 N on the rigid strings), with
    sensor gain error and noise."""
    force = _command(env).string_force
    force = force * (1. + gain * (2. * torch.rand_like(force) - 1.)) + noise * torch.randn_like(force)
    return force.clamp(0., 10.)


def privileged_touch(env: ManagerBasedRlEnv) -> torch.Tensor:
    term = _command(env)
    return torch.cat([term.string_force.clamp(0., 10.), term.pressing.flatten(1).float(),
                      _body_force(env)[:, None].clamp(0., 2.)], dim=1)


##
# Rewards.
##


def notes_hit(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _command(env).step['hits']


def note_timing(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _command(env).step['timing']


def notes_extra(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _command(env).step['extras']


def notes_missed(env: ManagerBasedRlEnv) -> torch.Tensor:
    return _command(env).step['misses']


def mutes(env: ManagerBasedRlEnv) -> torch.Tensor:
    s = _command(env).step
    return s['mutes_ok'] - s['mutes_failed']


def swing_angle(y: torch.Tensor) -> torch.Tensor:
    """Hinge angle that puts the strum point at ukulele-frame y (SwingStrummer.angle_for)."""
    target = torch.asin(((y - SWING['anchor_y']) / SWING['radius']).clamp(-1., 1.))
    wrap = lambda a: torch.atan2(torch.sin(a), torch.cos(a))
    a, b = wrap(target - SWING['base']), wrap(torch.pi - target - SWING['base'])
    return SWING['q0'] + torch.where(a.abs() <= b.abs(), a, b)


def reference(term: 'StrokeCommand', t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The scripted contact strummer's plan at episode time t ([envs]): strum point y in the ukulele frame and stage
    height offset (m), as experiments/hand_pose/strum_patterns.PatternStrummer.plan with the stroke depth of
    strum_contact.ContactStrummer. Strokes sweep from OVERSHOOT before the first string to OVERSHOOT past the last;
    between moves the hand returns along a smooth path, lifted by LIFT when it crosses the strings; a mute comes down
    over LAND, rests MUTE_HOLD and lifts over LAND. Checked against the scripted planner in the self-check."""
    top, bottom, mute_y, drop = META['top'], META['bottom'], META['mute_y'], META['mute_drop']
    lead = (META['y0'] - top) / ((META['y1'] - META['y0']) / SWEEP)
    kind, T = term.kind, term.time
    valid = kind != NONE
    mute = kind == MUTE
    down = kind == DOWN
    inf = torch.full_like(T, float('inf'))
    begin = torch.where(valid, torch.where(mute, T - LAND, T - lead), inf)
    end = torch.where(valid, torch.where(mute, T + MUTE_HOLD + LAND, T + SWEEP + lead), inf)
    ya = torch.where(mute, mute_y, torch.where(down, top, bottom))
    yb = torch.where(mute, mute_y, torch.where(down, bottom, top))
    za = torch.where(mute, LIFT, 0.)                   # a mute starts and ends lifted; a stroke at strum height
    t1 = t[:, None]
    k = torch.arange(T.shape[1], device=T.device).expand_as(T)

    # Inside a move.
    inside = (begin <= t1) & (t1 <= end)
    i_in = torch.where(inside, k, -1).amax(dim=1).clamp(min=0)
    g = lambda x: x.gather(1, i_in[:, None])[:, 0]
    u = ((t - g(begin)) / (g(end) - g(begin))).clamp(0., 1.)
    depth = torch.where(g(term.soft), META['soft_depth'], META['stroke_depth'])
    y_in = torch.where(g(mute), mute_y, g(ya) + (g(yb) - g(ya)) * u)
    tm = g(T)
    z_mute = torch.where(t < tm, LIFT + (-drop - LIFT) * _smooth((t - (tm - LAND)) / LAND),
                         torch.where(t <= tm + MUTE_HOLD, -drop, -drop + (LIFT + drop) * _smooth((t - tm - MUTE_HOLD) / LAND)))
    z_in = torch.where(g(mute), z_mute, -depth)

    # Between moves: from where the last one ended towards where the next one starts.
    ended = end < t1
    i_prev = torch.where(ended, k, -1).amax(dim=1)
    has_prev = i_prev >= 0
    p = lambda x, default: torch.where(has_prev, x.gather(1, i_prev.clamp(min=0)[:, None])[:, 0], default)
    prev_y = p(yb, torch.full_like(t, top))
    prev_z = p(za, torch.zeros_like(t))
    prev_end = p(end, torch.full_like(t, -float('inf')))
    coming = valid & (begin > t1)
    i_next = torch.where(coming, k, T.shape[1]).amin(dim=1)
    has_next = i_next < T.shape[1]
    n = lambda x: x.gather(1, i_next.clamp(max=T.shape[1] - 1)[:, None])[:, 0]
    next_y, next_z, next_begin = n(ya), n(za), n(begin)
    r1 = next_begin - .005
    r0 = torch.maximum(prev_end, r1 - RETURN_MAX)
    r0 = torch.where(r1 - r0 < .02, r1 - .02, r0)
    u = (t - r0) / (r1 - r0)
    s = _smooth(u)
    moves_y = (prev_y - next_y).abs() > 1e-9
    bump = torch.where(moves_y, LIFT * torch.sin(torch.pi * u.clamp(0., 1.)).clamp(min=0.) ** .5, 0.)
    y_ret = torch.where(u <= 0, prev_y, prev_y + s * (next_y - prev_y))
    z_ret = torch.where(u <= 0, prev_z, prev_z + s * (next_z - prev_z) + bump)
    same = ~moves_y & ((prev_z - next_z).abs() < 1e-9)
    y_ret = torch.where(same, next_y, y_ret)
    z_ret = torch.where(same, next_z, z_ret)
    y_between = torch.where(has_next, y_ret, prev_y)
    z_between = torch.where(has_next, z_ret, prev_z)

    any_in = inside.any(dim=1)
    return torch.where(any_in, y_in, y_between), torch.where(any_in, z_in, z_between)


def _smooth(u: torch.Tensor) -> torch.Tensor:
    u = u.clamp(0., 1.)
    return u * u * (3 - 2 * u)


def track(env: ManagerBasedRlEnv, std_y: float = .008, std_z: float = .003, coarse_y: float = .03,
          coarse_z: float = .01, mid_y: float = .015, mid_z: float = .005) -> torch.Tensor:
    """Shaping: the strum point follows the scripted strummer's plan (reference), at all times. The policy is not
    shown the reference; it has to produce the motion from the upcoming strokes it observes. Mean of a coarse term
    for y and one for z (signal from the start of training), a middle term for both, and a fine term for both
    (during a stroke the strings hold the fingers about 1.4 mm short of the planned depth, which std_z allows for).
    0 to 1."""
    term = _command(env)
    y_ref, z_ref = reference(term, term.episode_time())
    tip = tip_position(env)
    dy, dz = tip[:, 1] - y_ref, tip[:, 2] - (TIP_Z + z_ref)
    fine = torch.exp(-(dy / std_y) ** 2 - (dz / std_z) ** 2)
    mid = torch.exp(-(dy / mid_y) ** 2 - (dz / mid_z) ** 2)
    return (torch.exp(-(dy / coarse_y) ** 2) + torch.exp(-(dz / coarse_z) ** 2) + mid + fine) / 4.


def _body_force(env: ManagerBasedRlEnv) -> torch.Tensor:
    out = 0.
    for name in BODY_SENSORS:
        data = env.scene[name].data
        out = out + (data.force[..., 0].abs() * (data.found > 0)).amax(dim=-1)
    return out


def body_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Hand on the neck or the body of the ukulele (N, capped at 2)."""
    return _body_force(env).clamp(max=2.)


def string_overpress(env: ManagerBasedRlEnv, limit: float = 10.) -> torch.Tensor:
    """Pressing a string far harder than the scripted strokes do (N above the limit; they peak at 2 to 7 N)."""
    return (_command(env).string_force - limit).clamp(min=0.).sum(dim=1)


##
# strum-v2 (2026-12-04): shaping so that a policy producing the whole motion learns to sweep instead of hovering.
# Scoring (hits, extras, misses, mutes) is unchanged; these terms only add reward and, in training, an early stop.
##


def stroke_window(term: 'StrokeCommand', t: torch.Tensor) -> torch.Tensor:
    """True while a down or up stroke's planned move is under way: the span reference() sweeps it, from the lead
    before the first string to the lead past the last."""
    lead = abs(META['y0'] - META['top']) / (abs(META['y1'] - META['y0']) / SWEEP)
    stroke = (term.kind == DOWN) | (term.kind == UP)
    t1 = t[:, None]
    return (stroke & (term.time - lead <= t1) & (t1 <= term.time + SWEEP + lead)).any(dim=1)


def notes_near(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Partial credit for plucks of the right string in the right direction that miss the ±50 ms window, up to
    NEAR_WINDOW off (StrokeCommand.substep)."""
    return _command(env).step['near']


def notes_extra_ramped(env: ManagerBasedRlEnv, start: float = .2, ramp_steps: int = 24 * 400) -> torch.Tensor:
    """Extra notes, with a penalty that grows from start to full over the first ramp_steps env steps (400 PPO
    iterations at 24 steps each): early on, striking at the wrong time must not look worse than not striking."""
    progress = min(1., env.common_step_counter / ramp_steps)
    return _command(env).step['extras'] * (start + (1. - start) * progress)


def sweep(env: ManagerBasedRlEnv, std: float = .4, h: float = .004) -> torch.Tensor:
    """During a stroke: the strum point's speed across the strings matches the plan's (about 1 m/s). Pays for
    moving through the strings on time, which hovering beside them never does. 0 to 1."""
    term = _command(env)
    t = term.episode_time()
    y_now, _ = reference(term, t)
    y_before, _ = reference(term, t - h)
    v_ref = (y_now - y_before) / h
    return stroke_window(term, t) * torch.exp(-((term.tip_vy - v_ref) / std) ** 2)


def stroke_track(env: ManagerBasedRlEnv) -> torch.Tensor:
    """track() counted again during strokes only, where the earlier policies fell 35 mm behind."""
    term = _command(env)
    return stroke_window(term, term.episode_time()) * track(env)


def reference_preview(env: ManagerBasedRlEnv, horizons: tuple = (0., .02, .04, .08), scale: float = 20.) -> torch.Tensor:
    """strum-v2-ref (actor) and every strum-v2 critic: where the scripted plan puts the strum point now and a little
    ahead, relative to the strum point (y, z per horizon). In the frame the policy believes in."""
    term = _command(env)
    t = term.episode_time()
    tip = tip_position(env, observed=True)
    out = []
    for h in horizons:
        y, z = reference(term, t + h)
        out += [(y - tip[:, 1]) * scale, (TIP_Z + z - tip[:, 2]) * scale]
    return torch.stack(out, dim=1)


def off_path(env: ManagerBasedRlEnv, max_y: float = .04, max_z: float = .015, start_y: float = .12,
             start_z: float = .05, ramp_steps: int = 24 * 1000, steps: int = 3) -> torch.Tensor:
    """Training only (strum-v2): end the episode once the strum point has been more than max_y across or max_z
    above/below the plan for `steps` policy steps in a row (30 ms). A policy that lags behind a sweep or hovers
    away from the strings loses the rest of the episode's reward, as in DeepMimic's early termination. The limits
    start loose (start_y, start_z) and tighten linearly to max_y, max_z over ramp_steps env steps (1000 PPO
    iterations), so an untrained policy is not stopped at once."""
    term = _command(env)
    y_ref, z_ref = reference(term, term.episode_time())
    tip = tip_position(env)
    progress = min(1., env.common_step_counter / ramp_steps) if ramp_steps > 0 else 1.
    lim_y = start_y + (max_y - start_y) * progress
    lim_z = start_z + (max_z - start_z) * progress
    off = ((tip[:, 1] - y_ref).abs() > lim_y) | ((tip[:, 2] - (TIP_Z + z_ref)).abs() > lim_z)
    if not hasattr(env, '_strum_off_steps'):
        env._strum_off_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    count = env._strum_off_steps
    count.copy_(torch.where(env.episode_length_buf <= 1, torch.zeros_like(count), count))
    count.copy_(torch.where(off, count + 1, torch.zeros_like(count)))
    return count >= steps


def mute_window(term: 'StrokeCommand', t: torch.Tensor, lead: float = .02) -> torch.Tensor:
    """True from `lead` before a mute's slot to the end of its hold (MUTE_HOLD), when the strings must be pressed."""
    t1 = t[:, None]
    return ((term.kind == MUTE) & (term.time - lead <= t1) & (t1 <= term.time + MUTE_HOLD)).any(dim=1)


def mute_press(env: ManagerBasedRlEnv) -> torch.Tensor:
    """strum-v3-ref: during a mute, how well the strings are pressed: mean over the four strings of force / ON_N,
    capped at 1. A mute only counts when every string reaches ON_N for its whole hold, so the sparse mute reward
    gave no signal for getting partway there. 0 to 1."""
    term = _command(env)
    pressed = (term.string_force / ON_N).clamp(0., 1.).mean(dim=1)
    return mute_window(term, term.episode_time()) * pressed
