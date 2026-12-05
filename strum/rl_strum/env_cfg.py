"""Environment and PPO configuration for strumming RL."""
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as base_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.rl.config import RslRlModelCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from ..rl.chords import load_table
from . import mdp
from .scene import META, strum_hand_cfg, strum_ukulele_cfg

FINGER_PARTS = ContactMatch(mode='geom', pattern=r'strum_rh_(ff|mf|rf|lf)(proximal|middle|distal)_geom_1', entity=mdp.HAND)


def _sensors():
    strings = tuple(ContactSensorCfg(name=name, primary=FINGER_PARTS,
                                     secondary=ContactMatch(mode='geom', pattern='string_' + name[-1], entity='ukulele'),
                                     fields=('found', 'force'), reduce='maxforce', num_slots=1)
                    for name in mdp.STRING_SENSORS)
    hand = ContactMatch(mode='subtree', pattern='right_stage', entity=mdp.HAND)
    body = tuple(ContactSensorCfg(name=name, primary=hand,
                                  secondary=ContactMatch(mode='geom', pattern=geom, entity='ukulele'),
                                  fields=('found', 'force'), reduce='maxforce', num_slots=1)
                 for name, geom in zip(mdp.BODY_SENSORS, ('neck', 'body_proxy')))
    return strings + body


# Experiment conditions. 'strum-shift' matches the fretting condition v3-shift: same hidden ukulele shift, so the
# two hands can be tested together on a moved instrument.
VARIANTS = {
    'strum': {},
    'strum-shift': {'shift': True},       # ukulele moved by a hidden random amount each training episode
    'strum-residual': {'residual': True},  # swing and height: the scripted strummer's command + learned correction
    'strum-residual-shift': {'residual': True, 'shift': True},
    # strum-v2 (2026-12-04): the policy produces the whole motion (not residual), with shaping that pays for sweeping
    # through the strings on time (sweep speed, tracking during strokes, partial credit for near-miss plucks, an
    # extra-note penalty that ramps in) and, in training only, an early stop when the strum point leaves the plan.
    'strum-v2': {'shaping': True},
    # + the actor sees where the plan puts the strum point now and up to 80 ms ahead (a tracking input).
    'strum-v2-ref': {'shaping': True, 'ref': True},
    # Round 5 (2026-12-05): strum-v2-ref + a dense reward for pressing the strings during a mute (v2 policies
    # skipped every mute).
    'strum-v3-ref': {'shaping': True, 'ref': True, 'mute_press': True},
}


def make_strum_env_cfg(play: bool = False, split: str = 'train', variant: str = 'strum') -> ManagerBasedRlEnvCfg:
    """variant: an experiment condition from VARIANTS (evaluate in the variant the policy was trained in)."""
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant {variant!r}; known: {sorted(VARIANTS)}')
    opt = VARIANTS[variant]
    train = split == 'train' and not play
    actor = {
        'joint_pos': ObservationTermCfg(func=mdp.joint_pos, noise=Unoise(n_min=-.005, n_max=.005)),
        'joint_vel': ObservationTermCfg(func=mdp.joint_vel, noise=Unoise(n_min=-.05, n_max=.05)),
        'strum_point': ObservationTermCfg(func=mdp.strum_point),
        'strokes': ObservationTermCfg(func=mdp.strokes),
        'touch': ObservationTermCfg(func=mdp.string_touch),
        'actions': ObservationTermCfg(func=base_mdp.last_action, params={'action_name': 'strum'}),
    }
    if opt.get('ref'):
        actor['reference'] = ObservationTermCfg(func=mdp.reference_preview)
    critic = {**actor, 'contacts': ObservationTermCfg(func=mdp.privileged_touch)}
    if opt.get('shaping'):
        critic['reference'] = ObservationTermCfg(func=mdp.reference_preview)
    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(terrain=None, num_envs=1, env_spacing=.8, sensors=_sensors()),
        observations={'actor': ObservationGroupCfg(actor, enable_corruption=not play),
                      'critic': ObservationGroupCfg(critic, enable_corruption=False)},
        actions={'strum': mdp.StrumActionCfg(entity_name=mdp.HAND, residual=bool(opt.get('residual')))},
        commands={'strokes': mdp.StrokeCommandCfg(split=split, lead_in_s=(.3, .8) if train else (.5, .5))},
        events={'reset_hand': EventTermCfg(func=mdp.reset_hand, mode='reset', params={'noise': .05 if train else 0.})},
        rewards={
            'hit': RewardTermCfg(func=mdp.notes_hit, weight=1.),
            'timing': RewardTermCfg(func=mdp.note_timing, weight=.5),
            'extra': RewardTermCfg(func=mdp.notes_extra, weight=-.5),
            'missed': RewardTermCfg(func=mdp.notes_missed, weight=-1.),
            'mute': RewardTermCfg(func=mdp.mutes, weight=2.),
            'track': RewardTermCfg(func=mdp.track, weight=1.),
            'body_contact': RewardTermCfg(func=mdp.body_contact, weight=-.5),
            'overpress': RewardTermCfg(func=mdp.string_overpress, weight=-.5),
            'action_rate': RewardTermCfg(func=base_mdp.action_rate_l2, weight=-.005),
        },
        metrics={'substep_notes': MetricsTermCfg(func=mdp.substep_notes, per_substep=True)},
        terminations={'time_out': TerminationTermCfg(func=base_mdp.time_out, time_out=True),
                      'nan': TerminationTermCfg(func=base_mdp.nan_detection)},
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_ROOT, entity_name='ukulele',
                            lookat=(META['x'], 0., .02), distance=.45, elevation=-25., azimuth=150.),
        sim=SimulationCfg(nconmax=128, njmax=512,
                          mujoco=MujocoCfg(timestep=.002, iterations=20, ls_iterations=20,
                                           impratio=10, cone='elliptic', gravity=tuple(load_table()['gravity']))),
        decimation=5,
        episode_length_s=6.,
    )
    if opt.get('shaping'):
        cfg.rewards['extra'] = RewardTermCfg(func=mdp.notes_extra_ramped, weight=-.5)
        cfg.rewards['near'] = RewardTermCfg(func=mdp.notes_near, weight=.5)
        cfg.rewards['sweep'] = RewardTermCfg(func=mdp.sweep, weight=1.)
        cfg.rewards['stroke_track'] = RewardTermCfg(func=mdp.stroke_track, weight=2.)
        if opt.get('mute_press'):
            cfg.rewards['mute_press'] = RewardTermCfg(func=mdp.mute_press, weight=1.)
        if train:
            # Evaluation, the self-check and songs run whole episodes (their scripts also remove it).
            cfg.terminations['off_path'] = TerminationTermCfg(func=mdp.off_path)
    if opt.get('shift') and not play:
        # Training only; evaluation sets shifts explicitly (rl_strum_eval.py --shift-mm) and removes this event.
        cfg.events['instrument_shift'] = EventTermCfg(func=mdp.random_instrument_shift, mode='reset',
                                                      params={'max_mm': (2., 2., 1.)})
    cfg.scene.entities = {mdp.HAND: strum_hand_cfg(), 'ukulele': strum_ukulele_cfg()}
    return cfg


def strum_ppo_cfg(variant: str = 'strum') -> RslRlOnPolicyRunnerCfg:
    """Residual variants start with less exploration noise (0.1), so early training plays close to the script."""
    init_std = .1 if VARIANTS[variant].get('residual') else .3
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True,
                            # Lower than fretting's 0.5: at 0.5 the swing alone jitters about +/-5 cm every step.
                            distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': init_std, 'std_type': 'log',
                                              'std_range': [.02, .5]}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=.001),
        clip_actions=1.,
        experiment_name='strum_strum',
        wandb_project='strum-on-cue',
        num_steps_per_env=24,
        max_iterations=2000,
        save_interval=100,
    )
