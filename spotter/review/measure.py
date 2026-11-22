from spotter.analyse.video import analysis, value_at
from spotter.core import config as C
from spotter.core.edl import beat_len, cut_frames


def measure(edl):
    """Per-clip measurements + flags (pure reads of cached analysis)."""
    bl, fps, rows = beat_len(edl), edl["fps"], []
    cf = cut_frames(edl)
    from spotter.plan.sync import edl_accents, score
    acc = edl_accents(edl)                        # beat analyzer (cached per music window)
    for c, (start, nf, _) in zip(edl["clips"], cf):
        an = analysis(c["source"])
        r = dict(id=c["id"], sec=c.get("section", ""), flags=[])
        if an:
            r["move_in"] = value_at(an, "activity", c["in"], c["in"] + 0.2)       # moving at the cut?
            r["effort"] = c.get("effort", 0)
            r["h"] = value_at(an, "bh", c["in"], c["out"])
            cx, bw = value_at(an, "cx", c["in"], c["out"]), value_at(an, "bw", c["in"], c["out"])
            r["edge"] = min(cx - bw / 2, 1 - cx - bw / 2)
            r["luma"] = value_at(an, "luma", c["in"], c["out"])
            r["vis"] = value_at(an, "visibility", c["in"], c["out"])
            rep = c.get("rep")
            if rep:                               # frame-accurate: where does the cut land in the rep?
                r["entry"] = c["in"] - rep["start"]
                if c["in"] > rep["drive"]:
                    r["flags"].append("missed-drive")
                elif r["entry"] < -0.6 and not c.get("ramp"):
                    r["flags"].append("dead-lead-in")
            elif r["move_in"] < 0.25:
                r["flags"].append("static-cut")
            if r["h"] * c.get("zoom", 1) < C.MIN_SUBJECT_H:
                r["flags"].append("tiny")
            if r["edge"] < 0.01:
                r["flags"].append("edge")
            if r["vis"] < C.MIN_VISIBILITY:
                r["flags"].append("low-vis")
        h, m, _, st = score(c, bl, acc=acc)
        r["sync"] = f"{h}/{h + m}" if h + m else "-"
        r["hit"] = st / max(h, 1)
        if m > h and h + m >= 2:
            r["flags"].append("off-beat")
        r["beat_err"] = abs(start / fps - c["timeline_start"]) * fps          # frames off the beat grid
        rows.append(r)
    for a, b in zip(rows, rows[1:]):
        if "luma" in a and "luma" in b and abs(a["luma"] - b["luma"]) > 35:
            b["flags"].append("exposure-jump")
    return rows


def print_check(edl):
    rows = measure(edl)
    print(" #  section   entry  speed effort  h    edge  luma  beat±f sync  hit  flags   (entry = cut vs rep start, s)")
    for r in rows:
        c = edl["clips"][r["id"] - 1]
        sp = "ramp" if c.get("ramp") else f"{c['speed']:g}x"
        ent = f"{r['entry']:+.2f}" if "entry" in r else "  -  "
        print(f"{r['id']:>2}  {r['sec'][:8]:<8} {ent:>6} {sp:>5} {r.get('effort', 0):6.2f} "
              f"{r.get('h', 0):5.2f} {r.get('edge', 0):5.2f} {r.get('luma', 0):5.0f}  {r['beat_err']:5.1f}  {r['sync']:>4} {r.get('hit', 0):4.2f}  "
              f"{','.join(r['flags']) or '-'}")
    bad = sum(1 for r in rows if r["flags"])
    print(f"{bad}/{len(rows)} clips flagged · cut offset {edl.get('cut_offset', 0)} frames")
