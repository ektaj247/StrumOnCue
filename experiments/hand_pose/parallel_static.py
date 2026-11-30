"""Run draw_static.py for each chord of a seed in its own process, in parallel, and merge the pages.

The static check handles one chord at a time and uses one CPU core; chords are
independent, so one process per chord finishes in the time of the slowest chord.

    .venv/Scripts/python experiments/hand_pose/parallel_static.py --seed outputs/hand-pose/seed-new-slide-gravity \
        --out outputs/hand-pose/chord-pictures/new-static --jobs 14 -- --barre --thumb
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


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--seed', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--jobs', type=int, default=12)
    a.add_argument('extra', nargs=argparse.REMAINDER, help='flags passed to draw_static.py (after --)')
    a = a.parse_args()
    extra = [x for x in a.extra if x != '--']
    summary = json.loads((a.seed / 'summary.json').read_text())
    entry = next(c for c in summary['candidates'] if c['mount'] == 'x_30')
    work = a.out / 'parts'
    if a.out.exists():
        shutil.rmtree(a.out)
    work.mkdir(parents=True)
    queue = []
    for label in entry['selected_chords']:
        seed = work / f'seed-{label.replace("#", "sharp")}'
        copy_seed(a.seed.resolve(), seed)
        one = json.loads((seed / 'summary.json').read_text())
        e = next(c for c in one['candidates'] if c['mount'] == 'x_30')
        e['selected_chords'] = [label]
        (seed / 'summary.json').write_text(json.dumps(one, indent=2) + '\n')
        queue.append((label, seed, work / f'out-{label.replace("#", "sharp")}'))
    running, done, started = [], [], time.time()
    while queue or running:
        while queue and len(running) < a.jobs:
            label, seed, out = queue.pop(0)
            log = open(work / f'{label.replace("#", "sharp")}.log', 'w')
            cmd = [sys.executable, str(HERE / 'draw_static.py'), '--seed', str(seed), '--out', str(out)] + extra
            running.append((label, out, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
        for item in list(running):
            label, out, proc, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                done.append((label, out, proc.returncode))
                print(f'{time.time() - started:6.0f} s  {label}: exit {proc.returncode}', flush=True)
        time.sleep(2)
    page = [f'# Static poses, {a.seed.name}', '',
            'Planned by the static check (no physics). Green spheres: target notes. Front: G string on top, nut on '
            'the right. End: down the neck from the headstock.', '']
    order = [label for label in entry['selected_chords']]
    for label in order:
        out = next(o for l, o, _ in done if l == label)
        md = out / 'chords.md'
        if not md.exists():
            page += [f'## {label}: no result (see parts/{label}.log)', '']
            continue
        for png in out.glob('*.png'):
            shutil.copy2(png, a.out / png.name)
        text = md.read_text(encoding='utf-8').split('\n')
        start = next(i for i, line in enumerate(text) if line.startswith('## '))
        page += text[start:]
    (a.out / 'chords.md').write_text('\n'.join(page) + '\n', encoding='utf-8')
    print('Open', a.out / 'chords.md')


if __name__ == '__main__':
    main()
