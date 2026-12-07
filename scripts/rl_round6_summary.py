import json, glob, re, csv, collections, statistics as st
def ms(v): return f"{st.mean(v):.3f} [{min(v):.3f}-{max(v):.3f}] n={len(v)}"
RUNS = r"(v4\+cue\+chordout|v4\+chordout|v4\+outcome|v4\+timing|v4\+cue|v4|v5)"
g, per_seed = collections.defaultdict(list), collections.defaultdict(dict)
for f in glob.glob("outputs/rl-eval-*/summary.json"):
    m = re.match(rf"rl-eval-(dev|train|heldout|chordout)-{RUNS}-s(\d+)-(\d+)$", f.split("/")[1])
    if not m or int(m.group(4)) < 15542000: continue
    s = json.load(open(f)); dt = "2ms" if s.get("physics_dt") else "4ms"
    g[(m.group(2), m.group(1), dt)].append(s["sound_held"])
    per_seed[(m.group(2), m.group(1), dt)][m.group(3)] = round(s["sound_held"], 3)
print("== sound rule held, mean [range] over seeds")
for k in sorted(g): print(f"{k[0]:17s} {k[1]:8s} {k[2]}  {ms(g[k])}   by seed {per_seed[k]}")
print("\n== chordout split, sound held by held-out target chord (mean over seeds)")
for run in ("v4", "v4+cue", "v4+chordout", "v4+cue+chordout"):
    agg = collections.defaultdict(list)
    for f in glob.glob(f"outputs/rl-eval-chordout-{run}-s*-*/results.csv"):
        if not re.search(rf"chordout-{re.escape(run)}-s\d+-\d+/", f): continue
        for r in csv.DictReader(open(f)):
            if r["target"] in ("Em7", "Csus4", "G", "Dm"): agg[r["target"]].append(float(r["sound_held"]))
    print(f"{run:17s}", {t: round(st.mean(v), 3) for t, v in sorted(agg.items())})
print("\n== Em on dev, per seed (v4+cue lost Em in 2 of the first 3 seeds)")
for run in ("v4", "v4+cue"):
    row = {}
    for f in glob.glob(f"outputs/rl-eval-dev-{run}-s*-*/results.csv"):
        m = re.search(rf"dev-{re.escape(run)}-s(\d+)-(\d+)/", f)
        if not m or json.load(open(f.replace("results.csv", "summary.json"))).get("physics_dt"): continue
        v = [float(r["sound_held"]) for r in csv.DictReader(open(f)) if r["target"] == "Em"]
        if v: row[m.group(1)] = round(st.mean(v), 2)
    print(f"{run:7s}", dict(sorted(row.items())))
