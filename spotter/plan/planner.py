"""Fill the beat grid with candidates → edl dict (pure).
"""
import numpy as np

from spotter.core import config as C
from spotter.core.edl import beat_len, retime, set_inout
from spotter.plan import story

HERO = ("hero", "final")


def fill(n, units):
    out, i = [], 0
    while n > 0:
        u = min(units[i % len(units)], n)
        out.append(u)
        n -= u
        i += 1
    return out


def pattern(n, drop, intro, slowmo=C.SLOWMO_COUNT, max_clips=C.MAX_CLIPS):
    """Beat pattern → [(beats, speed, section)] summing to n.

    Arc (music-phrase aware): intro 4s → build 4→2 → burst of 1-beat cuts into the drop → HOLD the hero
    on the drop (one bold shot, no cuts) → fast cuts after it → breather → slow-mo + final hero.
    """
    outro = 8 if n >= 32 else 0
    intro = min(intro, n - outro)
    drop = min(max(drop, intro), n - outro)
    peak_end = min(drop + C.PEAK_BEATS, n - outro)
    lead_in = drop - intro
    burst = 8 if lead_in >= 24 else 4 if lead_in >= 12 else 0
    mid = intro + (lead_in - burst) // 4 * 2
    slots = []

    def add(sec, beats, speed=1.0):
        slots.extend([b, speed, sec] for b in beats)
    add("intro", fill(intro, [4]))
    add("build", fill(mid - intro, [4]))
    add("build", fill(drop - burst - mid, [2]))
    add("burst", fill(burst, [1]))
    p = peak_end - drop
    if slowmo >= 1 and p >= 8:                     # 8 beats: room for a full rep in a speed ramp
        add("hero", [8], 0.5)
        p -= 8
    elif slowmo >= 1 and p >= 4:
        add("hero", [4], 0.5)
        p -= 4
    add("peak", fill(p, [2, 1, 1]))
    add("breather", fill(n - outro - peak_end, [4]))
    if outro:
        if slowmo >= 2:
            add("hero", [4], 0.5)
            add("final", [outro - 4])          # final hero ramps when it's a verified rep
        else:
            add("final", [outro])
    return coarsen(slots, max_clips)


def coarsen(slots, max_clips):
    """Merge equal adjacent clips (breather first, then build, peak, burst last) until the count fits."""
    order = [("breather", 4), ("build", 2), ("peak", 1), ("build", 4), ("intro", 4), ("peak", 2),
             ("burst", 1), ("breather", 8), ("burst", 2), ("peak", 4)]
    while len(slots) > max_clips:
        for sec, size in order:
            i = next((i for i in range(len(slots) - 1) if slots[i][2] == slots[i + 1][2] == sec
                      and slots[i][0] == slots[i + 1][0] == size and slots[i][1] == slots[i + 1][1] == 1.0), None)
            if i is not None:
                slots[i][0] *= 2
                del slots[i + 1]
                break
        else:
            break
    return [tuple(s) for s in slots]


def targets(slots):
    """Intensity target 0..1 per slot (percentile of activity)."""
    b = [i for i, s in enumerate(slots) if s[2] == "build"]
    out = []
    for i, (_, _, sec) in enumerate(slots):
        if sec == "build":
            k = b.index(i) / max(1, len(b) - 1)
            out.append(0.3 + 0.45 * k)
        else:
            out.append(dict(intro=0.15, burst=0.85, peak=0.95, breather=0.6).get(sec, 1.0))
    return out


FAST = {"rowing": 1.5, "farmers carry": 1.4}          # rhythmic movement reads as tempo when sped up


def speed_policy(sec, cand, slot_speed, tempo=None):
    """Speed is an editing decision: (speed, ramp?).
    Heavy verified reps on the drop / finale → slow-mo ramp; rhythmic work in high-energy
    sections → fast; form-driven lifts in the build → real time. With a story intent, the music decides:
    tempo 'fast' (busy, syncopated drums) speeds rhythmic work, 'slow' (open bars) slows a lift."""
    ex, rep = cand.get("exercise"), cand.get("rep")
    if sec in ("hero", "final") and rep and ex not in FAST:
        return 1.0, True
    if tempo == "fast" and ex in FAST:
        return FAST[ex], False
    if tempo == "slow" and slot_speed >= 1 and ex not in FAST and cand.get("fps", 30) >= 50:
        return 0.5, False
    if slot_speed < 1:
        return (0.5, False) if ex not in FAST else (1.0, False)
    if sec in ("burst", "peak") and ex in FAST:
        return FAST[ex], False
    if sec == "build" and ex in FAST:
        return 1.25, False
    return 1.0, False


def make_clip(cand, beats, speed, section, bl, ramp=False):
    clip = dict(id=0, source=cand["source"], **{"in": 0.0, "out": 0.0}, timeline_start=0.0, beats=int(beats),
                speed=float(speed), crop_center=cand["crop_center"], stabilize=bool(cand["stability"] < C.STABILIZE_BELOW),
                exercise=cand.get("exercise"), score=cand["score"],
                why=f"{section}: effort {cand.get('effort', 0):.2f} framing {cand.get('framing', 0):.2f} {cand.get('size')} {cand['reps']} reps"
                    + (" · must-include" if cand.get("must") else ""),
                section=section, cand=cand["id"], peak=cand["t"], bounds=cand["bounds"], limit=cand["limit"],
                activity=cand["activity"], effort=cand.get("effort", 0), framing=cand.get("framing", 0),
                act_win=cand.get("act_win"), act_win_t0=cand.get("act_win_t0", 0), rep=cand.get("rep"), pin_end=cand.get("pin_end"),
                ramp=[] if ramp else None,
                dim=cand.get("dim", False), size=cand.get("size"),
                subject_h=cand.get("subject_h", cand["bbox"][1]), zoom=cand.get("zoom", 1.0))
    return set_inout(clip, bl)


def ok(c, i, assigned, pool, slots, bl, relax):
    beats, speed, _ = slots[i]
    if relax < 2 and c["bounds"][1] - c["bounds"][0] < beats * bl * speed:
        return False
    used = [pool[j] for j in assigned if j is not None]
    if relax < 2 and any(u["source"] == c["source"] and abs(u["t"] - c["t"]) < C.SAME_SOURCE_GAP_S for u in used):
        return False
    if relax < 1:
        for k in (i - 1, i + 1):
            if 0 <= k < len(slots) and assigned[k] is not None:
                o = pool[assigned[k]]
                if o.get("exercise") == c.get("exercise") or (o["source"] == c["source"] and o.get("size") == c.get("size")):
                    return False
    return True


def lift_class(c):
    ex = (c.get("exercise") or "").lower()
    if any(k in ex for k in C.ISOLATION):
        return -1
    return 1 if any(k in ex for k in C.COMPOUND) and "rowing" not in ex else 0


def cost(c, pct, target, sec, speed):
    must = 10.0 if c.get("must") else 0.0
    if sec in HERO:                                   # big moments belong to big compound lifts
        must += 0.5 * lift_class(c)
    elif sec == "intro":                              # the title shot: wide, open background, not a curl
        must += 1.0 * min(lift_class(c), 0) - (0.3 if c.get("size") == "wide" else 0.0)
    grind = (c.get("rep") or {}).get("grind", 0)
    if sec == "hero":
        return -(c.get("effort", 0) + c.get("framing", 0) + c["score"] + 0.8 * grind) - must - (0.3 if speed < 1 and c["fps"] >= 50 else 0)
    if sec == "final":
        return -(c["score"] + c.get("framing", 0) + 0.5 * c.get("effort", 0) + 0.6 * grind) - must
    return abs(pct - target) - 0.5 * c["score"] - 0.4 * c.get("effort", 0) - 0.4 * c.get("framing", 0) - must


def source_penalty(c, i, assigned, pool):
    """Angle variety: discourage the same video back-to-back and overusing one video."""
    used = [pool[j]["source"] for j in assigned if j is not None]
    near = [pool[assigned[k]]["source"] for k in (i - 1, i + 1) if 0 <= k < len(assigned) and assigned[k] is not None]
    ex = [pool[j].get("exercise") for j in assigned if j is not None]
    cover = -0.35 if c.get("labeled") and c.get("exercise") not in ex else 0.0   # every labelled exercise appears
    return 0.3 * near.count(c["source"]) + 0.06 * used.count(c["source"]) + 0.05 * ex.count(c.get("exercise")) + cover


def select(pool, slots, bl, tg=None):
    acts = np.array([c["activity"] for c in pool])
    pct = acts.argsort().argsort() / max(1, len(pool) - 1)
    tg, assigned = tg or targets(slots), [None] * len(slots)
    heroes = [i for i, s in enumerate(slots) if s[2] == "hero"]
    order = heroes[:1] + [i for i, s in enumerate(slots) if s[2] == "final"] + heroes[1:]
    order += [i for i in range(len(slots)) if i not in order]
    for i in order:
        beats, speed, sec = slots[i]
        # Rules are weighted, not walls: breaking variety/gap rules costs 0.25 per level, so a far better
        # shot (effort, framing) can still win when footage is scarce.
        best = None
        for relax in range(3):
            for j, c in enumerate(pool):
                if j in assigned or not ok(c, i, assigned, pool, slots, bl, relax):
                    continue
                v = cost(c, pct[j], tg[i], sec, speed) + 0.45 * relax + source_penalty(c, i, assigned, pool)
                if best is None or v < best[0]:
                    best = (v, j)
        if best:
            assigned[i] = best[1]
        if assigned[i] is None:
            raise RuntimeError("ran out of candidates; try a shorter --length")
    return assigned


def fx_from_story(clips, its, bl):
    """Effects decided by the story map (each with a musical reason)."""
    for c, it in zip(clips, its):
        fx = it.get("fx")
        if fx == "freeze":
            c["fx"] = {"freeze": 1}
        elif fx == "punch":
            c["fx"] = {"punch": round(bl * (c["beats"] // 2), 3)}
        elif fx == "rewind" and c.get("exercise") not in FAST and not c.get("ramp"):
            c["fx"] = {"rewind": True}
        if c.get("fx"):
            set_inout(c, bl)
    return clips


def titles(clips, its, title):
    """'Kicker|Word/Payoff' → title on the first readable shot, payoff word on the drop hero."""
    if not title:
        return clips
    head, _, payoff = title.partition("/")
    for c, it in zip(clips, its):
        if it.get("text") == "title" and head:
            c["text"], c["text_style"] = head, "title"
            head = None
        elif it.get("text") == "payoff" and payoff:
            c["text"], c["text_style"] = payoff, "title"
    return clips


def fx_policy(clips, bl):
    """Effects as editing decisions, used sparingly where they carry meaning:
    freeze the lockout on the drop hero · zoom punches on alternate burst cuts ·
    one rewind on a lift in the peak · hold the final frame as the end card."""
    heroes = [c for c in clips if c.get("section") == "hero"]
    if heroes and heroes[0]["beats"] >= 8:
        heroes[0]["fx"] = {"freeze": 1}
    for k, c in enumerate(c for c in clips if c.get("section") == "burst"):
        if k % 2 == 1 and c["beats"] >= 2:
            c["fx"] = {"punch": round(bl * (c["beats"] // 2), 3)}
    lift = next((c for c in clips if c.get("section") == "peak" and c["beats"] >= 4
                 and c.get("exercise") not in FAST), None)
    if lift:
        lift["fx"] = {"rewind": True}
    if clips and clips[-1].get("section") == "final" and clips[-1]["beats"] >= 4:
        clips[-1]["fx"] = {"freeze": 1}
    for c in clips:
        if c.get("fx"):
            set_inout(c, bl)
    return clips


def punch_ins(clips):
    """Shot variety from the same footage: when two neighbours share source + shot size, punch in on the
    second one (only as far as keeps the whole body in frame)."""
    for a, b in zip(clips, clips[1:]):
        if a["source"] == b["source"] and a.get("size") == b.get("size") and b.get("zoom", 1) == 1:
            z = min(C.PUNCH_IN, 0.92 / max(b.get("subject_h") or 1, 0.3))
            if z >= 1.1:
                b["zoom"] = round(z, 2)
                b["why"] += f" · punch-in {b['zoom']}x"
    return clips


def plan(pool, music, fmt=C.FORMAT, fps=C.FPS, slowmo=C.SLOWMO_COUNT, acc=None, title=None):
    """1 music + workout analysis are inputs (pool, music window, acc = beat analyzer) →
    2 story: what each moment of the music needs → 3 plan: shots, speed, fx, words → edl."""
    bl = beat_len(music)
    intro = int(round(min(C.INTRO_S, 0.15 * music["duration"]) / bl / 4)) * 4   # short edits: short intro
    max_clips = max(4, round(C.MAX_CLIPS * music["duration"] / 60))      # ~30 clips per minute of edit
    slots = pattern(music["n_beats"], music["drop_beat"], intro, slowmo, min(max_clips, len(pool)))
    its = None
    if acc:
        slots = story.refine_cuts(slots, acc, music["drop_beat"])
        its = story.intents(slots, acc, music["drop_beat"])
    picks = select(pool, slots, bl, [x["target"] for x in its] if its else None)
    clips = []
    for i, j in enumerate(picks):
        beats, sp, sec = slots[i]
        speed, ramp = speed_policy(sec, pool[j], sp, its[i]["tempo"] if its else None)
        clips.append(make_clip(pool[j], beats, speed, sec, bl, ramp))
    clips = punch_ins(clips)
    clips = fx_from_story(clips, its, bl) if its else fx_policy(clips, bl)
    if its:
        clips = titles(clips, its, title)
    m = {k: music[k] for k in ("file", "start", "duration", "bpm", "drop_beat")}
    edl = dict(version=1, format=fmt, fps=fps, music=m, grade=dict(C.GRADE), cut_offset=C.CUT_OFFSET, clips=clips)
    if its:
        edl["story"] = its
    return retime(edl)
