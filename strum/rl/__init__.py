"""Goal-conditioned chord fretting in mjlab. Importing this registers the tasks.

26 chords, 650 directed changes (manifests/rl_split_v2.json).

Strum-Fret-Shadow            v2, training changes (518)
Strum-Fret-Shadow-Dev        v2, development changes (66)
Strum-Fret-Shadow-Heldout    v2, final held-out changes (66): run once, after the setup is frozen
Strum-Fret-Shadow-<variant>  an experiment condition from env_cfg.VARIANTS, e.g. Strum-Fret-Shadow-v3-touch;
                             combinations with '+', e.g. Strum-Fret-Shadow-v3-touch+posture (register_variant)
"""
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import VARIANTS, fret_ppo_cfg, make_fret_env_cfg

TASK = 'Strum-Fret-Shadow'

for _task, _split in ((TASK, 'train'), (TASK + '-Dev', 'dev'), (TASK + '-Heldout', 'heldout')):
    register_mjlab_task(task_id=_task, env_cfg=make_fret_env_cfg(split=_split),
                        play_env_cfg=make_fret_env_cfg(play=True, split=_split), rl_cfg=fret_ppo_cfg())


def register_variant(variant: str) -> str:
    """Register the training task for a variant (or '+' combination) and return its task id."""
    task = f'{TASK}-{variant}'
    register_mjlab_task(task_id=task, env_cfg=make_fret_env_cfg(variant=variant),
                        play_env_cfg=make_fret_env_cfg(play=True, variant=variant), rl_cfg=fret_ppo_cfg())
    return task


for _variant in VARIANTS:
    if _variant != 'v2':
        register_variant(_variant)
