"""Make sense of things: read the music (beat analyzer) against the edit's arc and decide, per slot,
what the moment needs: where exactly to cut, how intense the shot should be, its speed, its effect, and
where the words go. Pure functions; the planner turns these intents into clips.

Music character of a slot (from music.accents, one value per eighth):
  density  mean hit weight across the slot (busy drums → high)
  punch    hit weight on the cut itself (a cut on a kick/snare feels intended)
  sync     share of strong hits that fall off the beat (syncopation → fast, rhythmic footage)
"""
import numpy as np


SUB = 2                                              # accents are per eighth


def slot_music(acc, b0, beats):
    seg = acc[b0 * SUB:(b0 + beats) * SUB] or [dict(hit=0.0, kick=0, snare=0, full=0)]
    hits = np.array([a["hit"] for a in seg])
    strong = [k for k, a in enumerate(seg) if max(a["kick"], a["snare"]) > 0.45]
    return dict(density=round(float(hits.mean()), 3),
                punch=round(float(seg[0]["hit"]), 3),
                peak=round(float(hits.max()), 3),
                sync=round(sum(k % SUB for k in strong) / max(1, len(strong)), 2))


def refine_cuts(slots, acc, drop):
    """Move cuts (±1 beat) onto stronger hits inside a section. Never moves the drop, never makes a
    clip shorter than 1 beat (2 for build/breather), never crosses a section change."""
    slots = [list(s) for s in slots]
    b = 0
    starts = []
    for s in slots:
        starts.append(b)
        b += s[0]
    hit = lambda beat: acc[beat * SUB]["hit"] if 0 <= beat * SUB < len(acc) else 0.0
    for i in range(1, len(slots)):
        a, c = slots[i - 1], slots[i]
        if a[2] != c[2] or c[2] in ("burst", "hero") or starts[i] == drop:
            continue
        lo = 2 if a[2] in ("build", "breather") else 1
        best = (hit(starts[i]) + 0.08, 0)              # small bias: keep the regular pulse
        for d in (-1, 1):
            if a[0] + d >= lo and c[0] - d >= lo and starts[i] + d != drop:
                best = max(best, (hit(starts[i] + d), d))
        d = best[1]
        if d:
            a[0] += d
            c[0] -= d
            starts[i] += d
    return [tuple(s) for s in slots]


BASE = dict(intro=0.15, burst=0.85, peak=0.95, breather=0.55, hero=1.0, final=1.0)


def intents(slots, acc, drop):
    """Per slot: music character + what the shot should do."""
    out, b = [], 0
    burst_k = 0
    builds = [i for i, s in enumerate(slots) if s[2] == "build"]
    for i, (beats, speed, sec) in enumerate(slots):
        m = slot_music(acc, b, beats)
        if sec == "build":
            k = builds.index(i) / max(1, len(builds) - 1)
            target = 0.3 + 0.45 * k
        else:
            target = BASE.get(sec, 0.8)
        target = float(np.clip(target + 0.25 * (m["density"] - 0.45), 0.05, 1.0))   # busy music → harder shot
        it = dict(slot=i, beat=b, beats=beats, sec=sec, target=round(target, 2), **m,
                  tempo="normal", fx=None, text=None)
        # speed: the music decides. Busy, syncopated drums → rhythmic footage sped up; open, quiet bars of
        # 4+ beats → let a lift breathe in slow-mo; the drop hero always slows (set in the pattern).
        if speed < 1:
            it["tempo"] = "slow"
        elif sec in ("burst", "peak") and (m["density"] > 0.45 or m["sync"] > 0.3):
            it["tempo"] = "fast"
        elif sec == "breather" and beats >= 4 and m["density"] < 0.35:
            it["tempo"] = "slow"
        # effects with a reason
        if sec == "burst":
            if burst_k % 2 and beats >= 2 and m["punch"] > 0.6:
                it["fx"] = "punch"                     # zoom punch only when the cut lands on a real hit
            burst_k += 1
        out.append(it)
        b += beats
    hero = next((x for x in out if x["sec"] == "hero"), None)
    if hero and hero["beats"] >= 8:
        hero["fx"] = "freeze"                          # hold the lockout on the drop
    peaks = [x for x in out if x["sec"] == "peak" and x["beats"] >= 4 and x["tempo"] != "fast"]
    if peaks:                                          # one rewind, on the busiest peak slot (a drum fill)
        max(peaks, key=lambda x: x["density"])["fx"] = "rewind"
    if out and out[-1]["sec"] == "final" and out[-1]["beats"] >= 4:
        out[-1]["fx"] = "freeze"
    # words: the title goes on the first 4+ beat shot (time to read), the payoff word on the drop hero
    first = next((x for x in out if x["beats"] >= 4 and x["sec"] in ("intro", "build")), None)
    if first:
        first["text"] = "title"
    if hero:
        hero["text"] = "payoff"
    return out


def lines(its, clips=None):
    """Story map, one line per slot (≤30 lines)."""
    rows = ["  #  beats   section   music(dens/punch/sync)  target tempo  fx      text    shot"]
    for k, x in enumerate(its):
        c = clips[k] if clips and k < len(clips) else {}
        shot = f"{c.get('exercise') or '?'} {c.get('speed', 1):g}x" if c else ""
        rows.append(f"{k + 1:>3}  {x['beat']:>3}+{x['beats']:<3} {x['sec']:<9} {x['density']:.2f}/{x['punch']:.2f}/{x['sync']:.2f}"
                    f"          {x['target']:.2f}  {x['tempo']:<6} {x['fx'] or '-':<7} {x['text'] or '-':<7} {shot}")
    return rows[:30]
