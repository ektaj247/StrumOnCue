"""Environment and PPO configuration for the chord-fretting task (human-like setup since 2026-11-29)."""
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

from . import mdp
from .chords import load_table
from .scene import hand_cfg, ukulele_cfg

FINGERTIPS = ContactMatch(mode='geom', pattern=r'lh_(ff|mf|rf|lf)distal_collision', entity='hand')


def _sensors():
    def tip(name, geom):
        return ContactSensorCfg(name=name, primary=FINGERTIPS,
                                secondary=ContactMatch(mode='geom', pattern=geom, entity='ukulele'),
                                fields=('found', 'force', 'pos'), reduce='maxforce', num_slots=1)
    strings = tuple(tip(name, 'string_' + name[-1]) for name in mdp.STRING_SENSORS)
    whole_hand = ContactSensorCfg(name=mdp.HAND_SENSOR,
                                  primary=ContactMatch(mode='subtree', pattern='lh_forearm', entity='hand'),
                                  fields=('found', 'force'), reduce='maxforce', num_slots=16)
    return strings + (tip(mdp.NECK_SENSOR, 'neck'), whole_hand)


# Sound rule (evaluation only): every hand contact with each string, with where it touches.
SOUND_SENSORS = tuple(f'hand_string_{s}' for s in 'GCEA')
SOUND_SLOTS = 8


def _sound_sensors():
    hand = ContactMatch(mode='subtree', pattern='lh_forearm', entity='hand')
    return tuple(ContactSensorCfg(name=name, primary=hand,
                                  secondary=ContactMatch(mode='geom', pattern='string_' + name[-1], entity='ukulele'),
                                  fields=('found', 'force', 'pos'), reduce='maxforce', num_slots=SOUND_SLOTS)
                 for name in SOUND_SENSORS)


# Experiment conditions (docs/experiment-plan-v3.md). Each is v2 plus the listed changes.
VARIANTS = {
    'v2': {},
    'v3-assign': {'assign': True},        # policy sees each finger's pad-to-target vector
    'v3-touch': {'touch': True},          # policy sees noisy fingertip contact forces
    'v3-posture': {'posture': True},      # reward toward the calibrated finger joint angles
    'v3-residual': {'residual': True},    # action = calibrated finger command + correction
    'v3-arm': {'arm': True},              # policy also corrects the scripted arm placement
    'v3-chordout': {'chordout': True},    # trained without CHORD_OUT (combine with others in v3-full)
    'v3-shift': {'shift': True},          # ukulele moved by a hidden random amount each training episode
    'v3-timing': {'timing': True},        # level 3: sees the time to the next strum, rewarded for being ready by it
    'v3-adapt': {'adapt': True},          # training samples target chords the policy fails on more often
    # v4 (2026-12-04): the best learned conditions (assign, posture) plus the adaptive chord curriculum. Not residual:
    # the policy outputs the whole finger command. Combine with timing for songs: 'v4+timing'.
    'v4': {'assign': True, 'posture': True, 'adapt': True},
    # Round 5 (2026-12-05).
    'v3-cue': {'cue': True},              # deadlines and the on-cue reward of v3-timing, but the policy is not told
                                          # the time (separates knowing the deadline from the reward)
    'v3-fast': {'fast': True},            # training chord changes every 1.2-3.5 s (songs change about every 1.5 s)
                                          # and, with timing or cue, the on-cue reward doubled
    'v5': {'assign': True, 'posture': True, 'adapt': True, 'timing': True, 'fast': True},
    # Round 6 (2026-12-05). No early termination, so on_cue (weight 2) is +4 x chord_ok after the deadline plus a
    # term the policy cannot change. This is that +4 from the switch on, with no deadline: is the deadline needed?
    'v3-outcome': {'outcome': True},      # chord_ok weight 7 instead of 3
}


def variant_options(variant: str) -> dict:
    """Options for a variant name; '+' combines, e.g. 'v3-touch+posture'."""
    options = {}
    for part in variant.split('+'):
        name = part if part.startswith('v') else 'v3-' + part
        if name not in VARIANTS:
            raise ValueError(f'Unknown variant {part!r}; known: {sorted(VARIANTS)}')
        options.update(VARIANTS[name])
    return options


def make_fret_env_cfg(play: bool = False, split: str = 'train', sound: bool = False,
                      variant: str = 'v2') -> ManagerBasedRlEnvCfg:
    """sound: add the sensors the sound rule reads (scripts/rl_eval.py); training does not use them.
    variant: an experiment condition from VARIANTS (the evaluation must use the variant the policy was trained in)."""
    opt = variant_options(variant)
    if opt.get('chordout') and split == 'train':
        split = 'train-chordout'
    actor = {
        'joint_pos': ObservationTermCfg(func=mdp.joint_pos, noise=Unoise(n_min=-.005, n_max=.005)),
        'joint_vel': ObservationTermCfg(func=mdp.joint_vel, noise=Unoise(n_min=-.05, n_max=.05)),
        'fingertips': ObservationTermCfg(func=mdp.fingertip_pos),
        'goal': ObservationTermCfg(func=mdp.goal_frets),
        'actions': ObservationTermCfg(func=base_mdp.last_action),
    }
    if opt.get('assign'):
        actor['assignment'] = ObservationTermCfg(func=mdp.assignment)
    if opt.get('touch'):
        actor['touch'] = ObservationTermCfg(func=mdp.touch)
    if opt.get('timing'):
        actor['time_to_strum'] = ObservationTermCfg(func=mdp.time_to_strum)
    critic = {**actor,
              'targets': ObservationTermCfg(func=mdp.privileged_targets),
              'contacts': ObservationTermCfg(func=mdp.privileged_contacts)}
    cfg = ManagerBasedRlEnvCfg(
        # No floor: the hands and ukulele are fixed in space, and in this flat calibration frame a floor
        # would sit where a wall is once the scene stands upright (as in the frozen scenes).
        scene=SceneCfg(terrain=None, num_envs=1, env_spacing=.8,
                       sensors=_sensors() + (_sound_sensors() if sound else ())),
        observations={'actor': ObservationGroupCfg(actor, enable_corruption=not play),
                      'critic': ObservationGroupCfg(critic, enable_corruption=False)},
        actions={'fingers': mdp.FretActionCfg(entity_name='hand', residual=bool(opt.get('residual')),
                                              arm=bool(opt.get('arm')))},
        commands={'chord': mdp.ChordCommandCfg(resampling_time_range=(2.5, 3.5), split=split,
                                               hold_probability=.25 if split.startswith('train') and not play else 0.,
                                               adaptive=bool(opt.get('adapt')) and split.startswith('train') and not play)},
        events={'reset_to_chord': EventTermCfg(func=mdp.reset_to_chord, mode='reset',
                                               params={'noise': 0. if play else .02})},
        rewards={
            'reach': RewardTermCfg(func=mdp.reach, weight=1., params={'std': .04}),
            'reach_fine': RewardTermCfg(func=mdp.reach, weight=1., params={'std': .006}),
            'clear': RewardTermCfg(func=mdp.clear, weight=.5),
            'contacts': RewardTermCfg(func=mdp.correct_contacts, weight=1.),
            'chord_ok': RewardTermCfg(func=mdp.chord_ok, weight=3.),
            'unwanted': RewardTermCfg(func=mdp.unwanted_contact, weight=-1.),
            'action_rate': RewardTermCfg(func=base_mdp.action_rate_l2, weight=-.01),
        },
        metrics={'substep_unwanted': MetricsTermCfg(func=mdp.substep_unwanted, per_substep=True)},
        terminations={'time_out': TerminationTermCfg(func=base_mdp.time_out, time_out=True),
                      'nan': TerminationTermCfg(func=base_mdp.nan_detection)},
        viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_ROOT, entity_name='ukulele',
                            lookat=(.05, 0., .02), distance=.45, elevation=-25., azimuth=60.),
        sim=SimulationCfg(nconmax=64, njmax=256,
                          # Gravity as calibrated: straight down once the scene stands upright.
                          mujoco=MujocoCfg(timestep=.004, iterations=20, ls_iterations=20,
                                           impratio=10, cone='elliptic', gravity=tuple(load_table()['gravity']))),
        decimation=5,
        episode_length_s=9.,
    )
    if opt.get('posture'):
        cfg.rewards['posture'] = RewardTermCfg(func=mdp.posture, weight=1., params={'std': .3})
    if opt.get('outcome'):
        cfg.rewards['chord_ok'] = RewardTermCfg(func=mdp.chord_ok, weight=7.)
    if opt.get('timing') or opt.get('cue'):
        # Deadlines span the demo songs' change windows (114-435 ms, strum/sound_rule.py WINDOWS_S). With 'cue' and
        # without 'timing' the reward is the same but the policy does not observe the time to the strum.
        cfg.commands['chord'].deadline_range = (.10, .45)
        cfg.rewards['on_cue'] = RewardTermCfg(func=mdp.on_cue, weight=4. if opt.get('fast') else 2.)
    if opt.get('fast') and split.startswith('train') and not play:
        # Training only; evaluation fixes the period (rl_eval.py --period) and songs set their own switches.
        cfg.commands['chord'].resampling_time_range = (1.2, 3.5)
    if opt.get('shift') and not play:
        # Training only; evaluation sets shifts explicitly (rl_eval.py --shift-mm) and removes this event.
        cfg.events['instrument_shift'] = EventTermCfg(func=mdp.random_instrument_shift, mode='reset',
                                                      params={'max_mm': (2., 2., 1.)})
    cfg.scene.entities = {'hand': hand_cfg(), 'ukulele': ukulele_cfg()}
    if play:
        cfg.episode_length_s = int(1e9)
    return cfg


def set_physics_dt(cfg, dt):
    """Run the physics at dt seconds per step with the policy still deciding every 20 ms (the two-hand scene runs
    at 2 ms, which strumming needs; fretting trains at 4 ms)."""
    step = cfg.sim.mujoco.timestep * cfg.decimation
    cfg.decimation = round(step / dt)
    if abs(cfg.decimation * dt - step) > 1e-9:
        raise ValueError(f'{dt} s does not divide the {step} s policy step')
    cfg.sim.mujoco.timestep = dt


def fret_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True,
                            # Exploration noise may shrink but not grow: in the first run it rose
                            # from 0.5 to 3.1 under the entropy bonus.
                            distribution_cfg={'class_name': 'GaussianDistribution', 'init_std': .5, 'std_type': 'log',
                                              'std_range': [.02, .5]}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(entropy_coef=.001),
        clip_actions=1.,
        experiment_name='strum_fret',
        wandb_project='strum-on-cue',
        num_steps_per_env=24,
        max_iterations=3000,
        save_interval=100,
    )
