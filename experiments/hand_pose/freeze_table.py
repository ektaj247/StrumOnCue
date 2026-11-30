"""Freeze the chord table (user, 2026-11-23: "try all chords with a pad, see if it improves anything, then freeze the
chords with our best results").

Merges calibration runs made with one hand model (later runs override earlier ones for the same chord) into one
calibration folder with both scores, and writes the frozen table to docs/chords/. A chord is in the table when it
sounds right (sound rule, sound_rule.py: the main score); the strict rule is the second score.

    .venv/Scripts/python experiments/hand_pose/freeze_table.py                 # merge and write the table
    .venv/Scripts/python experiments/hand_pose/freeze_table.py --table-only    # rewrite the table (after sound_rule.py)
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from parallel_calibrate import move_chord  # noqa: E402

O = ROOT / 'outputs'
RUNS = [   # all with soft pad A on every fingertip (soft_pad.py); a later run wins unless its result is worse
    (O / 'holds-padtest-A', 'pad test: Am, C, Dm, C#m (and barre tries, superseded below)'),
    (O / 'holds-pad-all', 'all other chords'),
    (O / 'holds-pad-spread', 'E, D, Eb with pressing fingers spread before landing (--spread 0.15), as in the hard-tip '
                             'run that first passed E'),
    (O / 'holds-gmaj7-A', 'Gmaj7 with the idle-finger fix (--idle-wide)'),
    (O / 'holds-pad-cmring', 'Cm with a ring-finger barre, fingertip on C, idle-finger fix'),
]
SEED = O / 'hand-pose/seed-variants'
OUT = O / 'holds-final'
DOCS = ROOT / 'docs/chords'
STRINGS = ('G', 'C', 'E', 'A')
NAME = {'FF': 'index', 'MF': 'middle', 'RF': 'ring', 'LF': 'little'}
BARRE = {'Dsus2barre', 'Dbarre', 'Bm7', 'Gm7', 'Bb', 'Bbm', 'B', 'Cm', 'Gmaj7', 'B7', 'Bm', 'Dm7barre', 'Ebarre',
         'Ebbarre', 'Cm_ring'}


def frets_of(fingering):
    frets = {s: 0 for s in STRINGS}
    for _, s, n in fingering:
        frets[s] = max(frets[s], n)
    return ' '.join(str(frets[s]) for s in STRINGS)


def words(fingering):
    import barre
    out = []
    for finger, value in barre.group(fingering).items():
        strings, fret = barre.strings_of(value[0]), value[1]
        out.append(f'{NAME[finger]} {"barre " + "".join(strings) if barre.is_barre(value) else strings[0]}{fret}')
    return ', '.join(out) or 'all open'


def why(result):
    if result.get('pass'):
        return ''
    if 'error' in result:
        return result['error']
    bits = []
    for s, fraction in result['string_fraction'].items():
        if fraction < .95:
            bits.append(f'{s}: ' + ', '.join(result['string_wrong'].get(s, {})))
    return '; '.join(bits)


def main():
    if OUT.exists():
        raise SystemExit(f'{OUT} exists')
    chosen = {}
    for run, note in RUNS:
        summary = json.loads((run / 'summary.json').read_text())
        sound = json.loads((run / 'sound.json').read_text())['chords']
        for chord, record in summary['chords'].items():
            key = (sound[chord]['pass'], record['accepted'], sound[chord].get('sound_fraction', 0.))
            if chord not in chosen or key >= chosen[chord][4]:      # a later run wins unless it is worse
                chosen[chord] = (run, note, record, sound[chord], key)
    template = json.loads((O / 'holds-pad-all/summary.json').read_text())
    report = {k: v for k, v in template.items() if k not in ('chords', 'parallel_parts', 'all_pass')}
    report |= {'frozen': '2026-11-23', 'fingertip_pad': 'pad A (soft_pad.py): solref (0.01, 1), '
               'solimp (0.3, 0.95, 0.002), solmix 100 on every fingertip collision shape',
               'main_score': 'sound rule (sound_rule.py)', 'second_score': 'strict rule (accepted)',
               'sources': {r.relative_to(ROOT).as_posix(): n for r, n in RUNS}, 'chords': {}}
    OUT.mkdir()
    sound_out = {'chords': {}}
    for chord, (run, note, record, sound, _) in sorted(chosen.items()):
        record = move_chord(run / chord, OUT / chord, record)
        record['taken_from'] = run.relative_to(ROOT).as_posix()
        report['chords'][chord] = record
        sound_out['chords'][chord] = sound
    first = json.loads((O / 'holds-pad-all/sound.json').read_text())
    sound_out = {k: v for k, v in first.items() if k != 'chords'} | sound_out
    report['all_pass'] = all(r['accepted'] for r in report['chords'].values())
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT / 'sound.json').write_text(json.dumps(sound_out, indent=2) + '\n')

    write_table()


def pct(x):
    return '–' if x is None else f'{x * 100:.0f}%'


def write_table():
    """docs/chords/chord-table.md from outputs/holds-final (summary.json and sound.json, rescored by sound_rule.py).
    Measures (user, 2026-11-29): the sound rule decides; cleanliness and force margin are reported as numbers."""
    report = json.loads((OUT / 'summary.json').read_text())
    sound_out = json.loads((OUT / 'sound.json').read_text())
    rows = {'open': [], 'barre': []}
    for chord, record in sorted(report['chords'].items(), key=lambda kv: kv[0].lower()):
        rows['barre' if chord in BARRE else 'open'].append((chord, record, sound_out['chords'][chord]))
    table = sum(1 for k in rows for _, _, s in rows[k] if s['pass'])
    clean = sum(1 for k in rows for _, _, s in rows[k] if s['pass'] and not s.get('hold_unwanted_fraction')
                and not s.get('approach_unwanted_fraction'))
    weakest = [s['weakest_press_N'] for k in rows for _, _, s in rows[k] if s['pass'] and s.get('weakest_press_N')]
    lines = ['# Frozen chord table (frozen 2026-11-23; measures updated 2026-11-29)', '',
             'Every chord below was calibrated with physics in the human-like grip with real gravity, on the Shadow Hand '
             'with **soft fingertip pad A** on every fingertip (sinks about 0.4–0.7 mm when pressing, closer to a human '
             'fingertip, which sinks 1–3 mm; `experiments/hand_pose/soft_pad.py`). One hand model for the whole table, '
             'because a policy is trained on one hand.', '',
             '**Success: the sound rule** (`experiments/hand_pose/sound_rule.py`): during the 60 s hold, every string '
             'sounds its target note (pressed at the right fret with at least 0.01 N in total, nothing of the hand touching '
             'it between that fret and the bridge) for at least 95% of the time. **Measures reported beside it** (user, '
             '2026-11-29; `docs/risks.md`, entry 6):', '',
             "- **Clean hold / clean approach:** share of the hold, and of the way in (calibration's kept trial), with "
             'unwanted contact of 0.01 N or more: anything other than the allowed note contacts (finger on finger, palm, '
             "another string, the neck outside the finger's fret). 0% on both is what the old strict rule required.",
             "- **Weakest press:** the mean pressing force on the chord's most lightly pressed string, and as a share of "
             '1 N, the low end of what a real nylon string needs (force margin). Our strings are rigid, so this shows how '
             'far the simulation is from real pressing, not whether the note sounds.',
             '- **Ready margin** (how early a chord is ready before the next strum) belongs to chord changes: '
             '`experiments/hand_pose/song_player.py`.', '',
             f'**In the table: {table} chords** (sound rule); {clean} of them clean on the way in and while holding. '
             f'Weakest press across the table: {min(weakest):.2f}–{max(weakest):.2f} N (force margin '
             f'{min(weakest) * 100:.0f}–{max(weakest) * 100:.0f}% of 1 N). Calibration folder: `outputs/holds-final` (not in Git; '
             'made by `experiments/hand_pose/freeze_table.py`). Chart with diagrams: [chord-chart.md](chord-chart.md).', '']
    for kind, title in (('open', 'Open-position chords'), ('barre', 'Barre chords and barre variants')):
        lines += [f'## {title}', '', '| Chord | Frets (G C E A) | Fingers | Sounds right | Unwanted contact: hold / way in | '
                  'Weakest press (force margin) | Why not |', '|---|---|---|---|---|---|---|']
        for chord, record, sound in rows[kind]:
            w = sound.get('weakest_press_N')
            press = '–' if w is None else f'{w:.2f} N ({w * 100:.0f}% of 1 N)'
            if not record['fingering']:
                press = 'no pressed string'
            lines.append(f'| {chord} | {frets_of(record["fingering"])} | {words(record["fingering"])} | '
                         f'{"**yes**" if sound["pass"] else "no"} | {pct(sound.get("hold_unwanted_fraction"))} / '
                         f'{pct(sound.get("approach_unwanted_fraction"))} | {press} | {why(sound)} |')
        lines.append('')
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / 'chord-table.md').write_text(chr(10).join(lines), encoding='utf-8')
    print('Table:', table, 'chords sound right;', clean, 'of them clean; of', len(report['chords']))


if __name__ == '__main__':
    write_table() if '--table-only' in sys.argv else main()
