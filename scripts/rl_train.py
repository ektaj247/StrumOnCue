"""Train the chord-fretting or strumming policy. Same options as mjlab's train command.

    python scripts/rl_train.py Strum-Fret-Shadow --env.scene.num-envs 4096
    python scripts/rl_train.py Strum-Fret-Shadow-v3-touch+posture ...     (any variant or '+' combination)
    python scripts/rl_train.py Strum-Strum-Shadow --env.scene.num-envs 4096
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import strum.rl  # noqa: E402  (registers the tasks)
import strum.rl_strum  # noqa: E402,F401
from mjlab.scripts.train import main  # noqa: E402

if __name__ == '__main__':
    task = next((a for a in sys.argv[1:] if a.startswith(strum.rl.TASK + '-v')), None)
    if task and '+' in task:
        strum.rl.register_variant(task[len(strum.rl.TASK) + 1:])
    main()
