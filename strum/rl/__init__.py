"""Goal-conditioned chord fretting in mjlab. Importing this registers the tasks.

Human-like setup since 2026-11-29: 26 chords, 650 directed changes
(manifests/rl_split_v2.json).

Strum-Fret-Shadow          training changes only (518)
Strum-Fret-Shadow-Dev      development changes (66): score as often as needed while tuning
Strum-Fret-Shadow-Heldout  final held-out changes (66): run once, after the setup is frozen
"""
from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import fret_ppo_cfg, make_fret_env_cfg

for _task, _split in (('Strum-Fret-Shadow', 'train'), ('Strum-Fret-Shadow-Dev', 'dev'),
                      ('Strum-Fret-Shadow-Heldout', 'heldout')):
    register_mjlab_task(task_id=_task, env_cfg=make_fret_env_cfg(split=_split),
                        play_env_cfg=make_fret_env_cfg(play=True, split=_split), rl_cfg=fret_ppo_cfg())
