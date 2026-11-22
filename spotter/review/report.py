"""Contact sheet (≤30 thumbs, 160 px, numbered, ≤1600 px wide) and report.md.
"""
from pathlib import Path


def mmss(t):
    return f"{int(t // 60)}:{t % 60:05.2f}"


def report(edl, out):
    mu = edl["music"]
    lines = ["# Montage report\n", f"Music: `{mu['file']}` from {mmss(mu['start'])}, {mu['duration']:.2f}s, "
             f"{mu['bpm']:.2f} BPM, drop at beat {mu.get('drop_beat')}\n",
             "| # | at | beats | speed | source | in–out | exercise | score | why |", "|---|---|---|---|---|---|---|---|---|"]
    for c in edl["clips"]:
        lines.append(f"| {c['id']} | {c['timeline_start']:.2f} | {c['beats']} | {c['speed']:g} | {Path(c['source']).name} "
                     f"| {mmss(c['in'])}–{mmss(c['out'])} | {c.get('exercise')} | {c['score']:.2f} | {c['why']} |")
    Path(out).write_text("\n".join(lines) + "\n")
    return out
