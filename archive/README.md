# Archive

Things no longer used or referred to by the active project, kept because they record how it got here or could be useful again (user, 2026-11-29). Nothing here is maintained or tested; paths inside these files may need adjusting before they run.

| Path | What it is | Why kept |
|---|---|---|
| `scripts/` | Early diagnostics and demos from the first, palm-down setup (October–November 2026): finding and holding the C chord (`find_c_contact.py`, `test_c_*.py`, `sweep_c_coordinated.py`, ...), the first two-hand demo (`bimanual_scene.py`, `run_two_hand_demo.py`) | Written up in `docs/experiments/`; show how the first setup was debugged |
| `hand_pose/calibrate_with_space.py` | Calibration with idle fingers making room | Superseded by `experiments/hand_pose/fretting_with_space.py` |
| `hand_pose/right_hand.py` | Strumming hand mounted at an angle | Rejected as not human-like (hand-pose log, step 18); `fretting_with_space.py --right-angle` still loads it from here |
| `hand_pose/barre_reach.py` | Early barre placement test | Replaced by `experiments/hand_pose/barre_place.py` |
| `docs/local-smoke-versions.txt` | Package versions of the first local smoke test | Record of the first setup |
| `docs/mjlab_hand_commit.txt` | The Shadow Hand submodule commit at the start | Git's submodule pointer now records this |

Generated runs that are no longer used are in `outputs/archive/` (not in Git); see its README.
