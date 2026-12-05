import json, glob, re, statistics as st, collections
def ms(v): return f"{st.mean(v):.3f}" + (f" [{min(v):.3f}-{max(v):.3f}]" if len(v) > 1 else "")
print("== fretting dev / train (sound rule)")
g = collections.defaultdict(list)
for f in glob.glob("outputs/rl-eval-*/summary.json"):
    m = re.match(r"rl-eval-(dev|train)-(v5|v4\+cue|v4\+timing)-s\d+-\d+", f.split("/")[1])
    if m: g[(m.group(2), m.group(1))].append(json.load(open(f))["sound_held"])
for k in sorted(g): print(f"{k[0]:10s} {k[1]:5s} n={len(g[k])}  sound {ms(g[k])}")
print("\n== strumming (ref variants)")
for f in sorted(glob.glob("outputs/rl-strum-eval-*/summary.json")):
    s = json.load(open(f))
    if s.get("variant") in ("strum-v3-ref",) or (s.get("variant") == "strum-v2-ref" and "1554" in f):
        print(f"{f.split('/')[1]:34s} {s['variant']:13s} F1 {s['note_f1']:.3f}  mutes {s.get('mute_success')}  extras {s['extra_rate']:.3f}")
print("\n== songs: mean over runs, per pairing and song")
G = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob("outputs/rl-song-*/summary.json"):
    tag = f.split("/")[1]
    song = next((x for x in ("fly-me-to-the-moon", "riptide", "stand-by-me", "viva-la-vida") if x in tag), None)
    if not song: continue
    if tag.startswith("rl-song-cue-v3ref"): grp = "v4+cue x strum-v3-ref"
    elif tag.startswith("rl-song-cue-"): grp = "v4+cue x strum-v2-ref"
    elif tag.startswith("rl-song-v5-v3ref"): grp = "v5 x strum-v3-ref"
    elif tag.startswith("rl-song-v5-"): grp = "v5 x strum-v2-ref"
    elif tag.startswith("rl-song-v4t-strum-v2-ref"): grp = "v4+timing x strum-v2-ref (r4)"
    elif tag.startswith("rl-song-diag"): grp = "DIAG scripted fret x " + ("strum-v2-ref" if "v2-ref" in tag else "strum-v2")
    else: continue
    s = json.load(open(f))
    for k in ("song_f1", "rhythm_f1", "chord_at_stroke"): G[(grp, song)][k].append(s[k])
for (grp, song), d in sorted(G.items()):
    print(f"{grp:32s} {song:19s} n={len(d['song_f1']):2d}  song {ms(d['song_f1'])}  rhythm {st.mean(d['rhythm_f1']):.3f}  chord@stroke {st.mean(d['chord_at_stroke']):.3f}")
