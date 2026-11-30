"""Calibrate each chord of a seed in its own process, in parallel, and merge into one calibration folder.

Calibration treats chords one after another and uses one CPU core; chords are
independent (each has its own scene, approach and hold), so one process per chord
gives the same result in the time of the slowest chord. Chords already accepted in
--reuse folders are copied instead of recalibrated (same rule as --resume-from:
only valid when the new settings would not change them).

    .venv/Scripts/python experiments/hand_pose/parallel_calibrate.py --seed outputs/hand-pose/seed-all-slide-gravity \
        --output outputs/holds-human-all --reuse outputs/holds-human-27b-nut6 --jobs 14 -- \
        --last-chords --barre --thumb --slide --fret-margin 3 --nut-margin 6
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def copy_seed(source, target):
    """Copy a seed folder; mesh paths in its XML files are made absolute so the copy works at any depth."""
    import xml.etree.ElementTree as ET
    shutil.copytree(source, target)
    for xml in target.glob('*.xml'):
        root = ET.parse(xml).getroot()
        compiler = root.find('compiler')
        if compiler is not None and compiler.get('meshdir'):
            compiler.set('meshdir', str((source / compiler.get('meshdir')).resolve()))
            ET.ElementTree(root).write(xml)


def move_chord(source_dir, target_dir, record):
    """Copy a calibrated chord folder; its scene's mesh path is rewritten for the new location and the recorded
    scene hash updated to match (so --resume-from still checks the file it will load)."""
    import hashlib
    import os
    import xml.etree.ElementTree as ET
    shutil.copytree(source_dir, target_dir)
    scene = target_dir / 'scene.xml'
    root = ET.parse(scene).getroot()
    compiler = root.find('compiler')
    if compiler is not None and compiler.get('meshdir'):
        assets = (source_dir / compiler.get('meshdir')).resolve()
        compiler.set('meshdir', os.path.relpath(assets, target_dir).replace(os.sep, '/'))
        ET.ElementTree(root).write(scene)
        record = dict(record, scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(), moved_from=os.path.relpath(source_dir, ROOT).replace(os.sep, '/'))
    return record


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--seed', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--reuse', type=Path, nargs='*', default=[], help='calibrations whose accepted chords are copied')
    a.add_argument('--jobs', type=int, default=12)
    a.add_argument('extra', nargs=argparse.REMAINDER, help='flags for fretting_with_space.py calibrate (after --)')
    a = a.parse_args()
    extra = [x for x in a.extra if x != '--']
    if a.output.exists():
        raise SystemExit(f'{a.output} exists')
    summary = json.loads((a.seed / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    reused = {}
    for folder in a.reuse:
        for chord, record in json.loads((folder / 'summary.json').read_text())['chords'].items():
            if record['accepted']:
                reused[chord] = (folder, record)
    work = a.output.parent / (a.output.name + '-parts')
    work.mkdir(parents=True)
    queue = []
    for label in entry['selected_chords']:
        chord = 'G' if label == 'G3' else label
        if chord in reused and reused[chord][1]['fingering'] == entry['chords'][label]['fingering']:
            continue
        safe = label.replace('#', 'sharp')
        seed = work / f'seed-{safe}'
        copy_seed(a.seed.resolve(), seed)
        one = json.loads((seed / 'summary.json').read_text())
        e = next(c for c in one['candidates'] if c['mount'] == 'x_30')
        e['selected_chords'] = [label]
        (seed / 'summary.json').write_text(json.dumps(one, indent=2) + '\n')
        queue.append((label, chord, seed, work / f'holds-{safe}'))
    print(f'{len(queue)} chords to calibrate, {len(reused)} accepted chords available to reuse', flush=True)
    running, done, started = [], [], time.time()
    while queue or running:
        while queue and len(running) < a.jobs:
            label, chord, seed, out = queue.pop(0)
            log = open(work / f'{out.name}.log', 'w')
            cmd = [sys.executable, str(HERE / 'fretting_with_space.py'), 'calibrate', '--placements', str(seed),
                   '--output', str(out)] + extra
            running.append((label, chord, out, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
        for item in list(running):
            label, chord, out, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                done.append((label, chord, out, proc.returncode))
                record = None
                if (out / 'summary.json').exists():
                    record = json.loads((out / 'summary.json').read_text())['chords'].get(chord)
                verdict = 'accepted' if record and record['accepted'] else 'not accepted' if record else 'no result'
                print(f'{time.time() - started:6.0f} s  {chord}: {verdict} (exit {proc.returncode})', flush=True)
        time.sleep(5)
    # Merge: the first finished part's summary is the template; every chord folder is copied in.
    a.output.mkdir()
    merged = None
    for label, chord, out, code in done:
        if not (out / 'summary.json').exists():
            continue
        part = json.loads((out / 'summary.json').read_text())
        if merged is None:
            merged = {k: v for k, v in part.items() if k != 'chords'}
            merged['chords'] = {}
            merged['parallel_parts'] = []
        merged['chords'][chord] = move_chord(out / chord, a.output / chord, part['chords'][chord])
        merged['parallel_parts'].append(str(out))
    for chord, (folder, record) in reused.items():
        if chord in merged['chords'] or not any(
                ('G' if l == 'G3' else l) == chord for l in entry['selected_chords']):
            continue
        merged['chords'][chord] = record
        shutil.copytree(folder / chord, a.output / chord)
        merged.setdefault('reused_from', {})[chord] = str(folder)
    (a.output / 'summary.json').write_text(json.dumps(merged, indent=2) + '\n')
    accepted = [c for c, r in merged['chords'].items() if r['accepted']]
    print(f'Merged {len(merged["chords"])} chords into {a.output}: {len(accepted)} accepted', flush=True)
    print('Not accepted:', [c for c, r in merged['chords'].items() if not r['accepted']], flush=True)


if __name__ == '__main__':
    main()
