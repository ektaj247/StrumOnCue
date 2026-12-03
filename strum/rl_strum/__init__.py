"""Strumming RL in mjlab: the right hand plays strum patterns on open strings. Importing this registers the tasks.

Patterns P1-P8 at four training tempos (strum.strum_patterns): 26 training pairs, 2 development pairs, and two
held-out sets: 4 pattern x tempo pairs whose pattern and tempo were each trained at other pairs, and every pattern
at two untrained tempos (102 and 138 BPM).

Strum-Strum-Shadow                 training pairs
Strum-Strum-Shadow-Dev             development pairs
Strum-Strum-Shadow-Heldout-Pair    held-out pairs: run once, after the setup is frozen
Strum-Strum-Shadow-Heldout-Tempo   held-out tempos: run once, after the setup is frozen
Strum-Strum-Shadow-shift           training pairs, ukulele moved by a hidden random amount each episode
Strum-Strum-Shadow-residual        swing and height = scripted strummer's command + learned correction
Strum-Strum-Shadow-residual-shift  both
"""
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import VARIANTS, make_strum_env_cfg, strum_ppo_cfg

TASK = 'Strum-Strum-Shadow'
SPLIT_TASKS = {'train': TASK, 'dev': TASK + '-Dev', 'heldout-pair': TASK + '-Heldout-Pair',
               'heldout-tempo': TASK + '-Heldout-Tempo'}

for _split, _task in SPLIT_TASKS.items():
    register_mjlab_task(task_id=_task, env_cfg=make_strum_env_cfg(split=_split),
                        play_env_cfg=make_strum_env_cfg(play=True, split=_split), rl_cfg=strum_ppo_cfg())

for _variant in VARIANTS:
    if _variant != 'strum':
        register_mjlab_task(task_id=f"{TASK}-{_variant.removeprefix('strum-')}",
                            env_cfg=make_strum_env_cfg(variant=_variant),
                            play_env_cfg=make_strum_env_cfg(play=True, variant=_variant),
                            rl_cfg=strum_ppo_cfg(_variant))
