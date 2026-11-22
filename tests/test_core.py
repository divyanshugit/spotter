import numpy as np
import pytest

from spotter.analyse import pose as A
from spotter.analyse.music import choose_window
from spotter.core import edl as E
from spotter.plan import candidates as K
from spotter.plan.planner import pattern, plan
from spotter.plan.revise import set_clip, swap


def fake_pool(n=60, sources=3):
    rng = np.random.default_rng(0)
    pool = []
    for i in range(n):
        t = 20.0 + (i // sources) * 15
        pool.append(dict(id=f"c{i + 1}", source=f"v{i % sources}.mp4", t=t, bounds=[t - 4, t + 4], limit=[0, 2000],
                         reps=4, fps=60, score=float(rng.uniform(.4, .9)), activity=float(rng.uniform(.3, 1)),
                         rep_clarity=.7, visibility=.9, sharpness=.8, stability=.9, crop_center=[.5, .5], bbox=[.3, .8],
                         exercise=f"cluster_{i % 5}"))
    return pool


@pytest.mark.parametrize("n,drop", [(128, 56), (96, 40), (80, 36), (64, 24), (10, 4), (140, 64)])
def test_pattern_sums_and_counts(n, drop):
    slots = pattern(n, drop, 16)
    assert sum(b for b, _, _ in slots) == n
    assert len(slots) <= 30
    assert all(b >= 1 for b, _, _ in slots)
    if n >= 64:
        assert sum(1 for _, s, _ in slots if s < 1) == 2


def test_beat_grid_window():
    beats = list(np.arange(0.31, 200, 60 / 128))
    tr = dict(file="m.mp3", duration=200.0, beats=beats, phase=0, drop=90.0)
    mw = choose_window(tr, 60)
    assert abs(mw["bpm"] - 128) < 0.01
    assert mw["n_beats"] == 128 and abs(mw["duration"] - 60) < 1e-3
    assert 0 <= mw["drop_beat"] <= 128 and mw["drop_beat"] % 4 == 0
    assert abs(((mw["start"] - 0.31) / (60 / 128)) % 4) < 1e-3       # snapped to a downbeat
    assert choose_window(tr, 60, from_start=True)["start"] == pytest.approx(0.31)


def make_edl():
    mw = dict(file="m.mp3", start=10.0, duration=128 * 60 / 128, bpm=128.0, n_beats=128, drop_beat=56)
    return plan(fake_pool(), mw), fake_pool()


def test_plan_invariants_and_rules():
    edl, _ = make_edl()
    assert E.problems(edl) == []
    assert 20 <= len(edl["clips"]) <= 30
    for (a, _), c in zip(E.frame_bounds(edl), edl["clips"]):
        assert abs(a / 30 - c["timeline_start"]) <= 1 / 30 + 1e-9
    assert sum(nf for _, nf in E.frame_bounds(edl)) == round(60 * 30)


def test_revisions_keep_invariants():
    edl, pool = make_edl()
    old = edl["clips"][6]["cand"]
    assert swap(edl, pool, 7) == [7] and edl["clips"][6]["cand"] != old
    set_clip(edl, 12, beats=1)
    set_clip(edl, 3, speed=0.5)
    set_clip(edl, 2, move=5)
    assert [p for p in E.problems(edl) if "exercise" not in p and "source" not in p] == []


def test_sets_and_candidates_synthetic():
    from spotter.analyse.exercises import Library, recognize
    fps, n = 10, 600
    P, V = _pose(n, fps, lambda t: np.where((t > 10) & (t < 40), (1 - np.cos(2 * np.pi * t / 2.5)) / 2, 0))
    lm = np.concatenate([P / 600, V[:, :, None]], 2).astype(np.float32)
    an = A.series(lm, fps)
    an.update(sample_fps=fps, n=n, meta=dict(duration=60.0, fps=60, width=600, height=600), cuts=[30.0], sharpness=[100.0] * n,
              motion=[0.001] * n, luma=[120.0] * n)
    feats = A.pose_features(lm)
    sets = recognize(an, feats, Library([]))                     # nothing labelled: a repeating unknown set
    assert [s["name"] for s in sets] == ["unknown"]
    assert abs(sets[0]["t0"] - 10) <= 1.5 and abs(sets[0]["t1"] - 40) <= 1.5 and 10 <= len(sets[0]["reps"]) <= 12
    cands = K.propose(an, feats, "v.mp4")
    assert cands and all(10 <= c["t"] <= 40 and abs(c["t"] - 30) >= 1.5 for c in cands)
    pool = K.finalize(cands)
    assert pool[0]["id"] == "c1" and all("exercise" in c for c in pool)


@pytest.mark.parametrize("length,beats", [(30, 64), (120, 256), (180, 384)])
def test_custom_lengths(length, beats):
    mw = dict(file="m.mp3", start=0.0, duration=beats * 60 / 128, bpm=128.0, n_beats=beats, drop_beat=beats * 45 // 100 // 4 * 4)
    edl = plan(fake_pool(120, 6), mw)
    assert E.problems(edl) == [] and len(edl["clips"]) <= round(30 * mw["duration"] / 60)


def test_parse_length():
    from spotter.cli import parse_length
    assert [parse_length(x) for x in ("45", "90s", "2m", "1:30", "1.5min")] == [45, 90, 120, 90, 90]


def test_cut_offset_keeps_total_and_shifts_cuts():
    edl, _ = make_edl()
    base = E.frame_bounds(edl)
    edl["cut_offset"] = -2
    cf = E.cut_frames(edl)
    assert sum(nf for _, nf, _ in cf) == sum(nf for _, nf in base)
    assert cf[0][0] == 0 and all(s == b[0] - 2 for (s, _, _), b in zip(cf[1:], base[1:]))
    assert all(abs(lead - 2 / 30) < 1e-9 for _, _, lead in cf[1:])


def test_punch_in_on_same_angle_neighbours():
    from spotter.plan.planner import punch_ins
    a = dict(source="v.mp4", size="medium", subject_h=0.6, zoom=1.0, why="")
    b = dict(a)
    punch_ins([a, b])
    assert a["zoom"] == 1.0 and 1.1 <= b["zoom"] <= 1.3 and b["subject_h"] * b["zoom"] <= 0.92 + 1e-9


@pytest.mark.parametrize("fx", [{"freeze": 1}, {"rewind": True}, {"freeze": 1, "rewind": True}, {"punch": 0.4}])
def test_fx_keep_timing(fx):
    from spotter.core.edl import set_inout, source_span
    edl, _ = make_edl()
    bl = E.beat_len(edl)
    c = edl["clips"][5]
    c["fx"] = fx
    set_inout(c, bl)
    assert abs(source_span(c, bl) - c["beats"] * bl) < 2e-3
    assert [p for p in E.problems(edl) if "exercise" not in p and "source" not in p] == []


def test_sync_puts_drives_on_beats(monkeypatch):
    from spotter.plan import sync
    bl = 0.4
    clip = dict(source="x", beats=4, speed=1.0, peak=10.0, bounds=[8.0, 14.0], limit=[0.0, 20.0],
                **{"in": 9.93, "out": 9.93 + 1.6})
    ev = [10.25, 10.65]                                   # drives 0.4 s apart, phase off the grid
    monkeypatch.setattr(sync, "events", lambda c: ev)
    assert sync.score(clip, bl, ev)[0] == 0
    assert sync.optimize(clip, bl)
    h, m, _, _ = sync.score(clip, bl, ev)
    assert h == 2 and m == 0
    assert abs((clip["out"] - clip["in"]) / clip["speed"] - 1.6) < 1e-6   # timeline length unchanged


def _acc(n_beats, strong=()):
    acc = [dict(t=k * 0.2, kick=0.0, snare=0.0, full=0.1, hit=0.2) for k in range(n_beats * 2)]
    for b in strong:
        acc[b * 2].update(kick=1.0, full=1.0, hit=1.0)
    return acc


def test_story_moves_cuts_onto_hits_but_never_the_drop():
    from spotter.plan.story import refine_cuts
    slots = [(4, 1.0, "build"), (4, 1.0, "build"), (8, 0.5, "hero")]
    out = refine_cuts(slots, _acc(16, strong=(5,)), drop=8)
    assert [s[0] for s in out] == [5, 3, 8]                 # cut moved from beat 4 to the kick on beat 5
    assert sum(s[0] for s in out) == 16 and out[2][0] == 8   # drop (beat 8) untouched


def test_story_intents_title_payoff_and_tempo():
    from spotter.plan.story import intents
    slots = [(8, 1.0, "intro"), (4, 1.0, "peak"), (8, 0.5, "hero"), (4, 1.0, "final")]
    acc = _acc(24, strong=range(8, 12))
    its = intents(slots, acc, drop=12)
    assert its[0]["text"] == "title" and its[2]["text"] == "payoff"
    assert its[1]["tempo"] == "fast" and its[2]["tempo"] == "slow"
    assert its[2]["fx"] == "freeze"


def _pose(n, fps, hip_cycle, wobble=None):
    """Synthetic pose (n frames, 33 landmarks): shoulders/wrists rise and fall with the hip cycle."""
    t = np.arange(n) / fps
    P = np.zeros((n, 33, 2))
    lift = 40 * hip_cycle(t)                                     # px the upper body rises
    P[:, [11, 12], 1] = 200 - lift[:, None]                      # shoulders
    P[:, [23, 24], 1] = 300                                      # hips stay put
    P[:, [25, 26], 1], P[:, [27, 28], 1] = 400, 500             # knees, ankles
    P[:, [11, 23, 25, 27], 0], P[:, [12, 24, 26, 28], 0] = 100, 120
    P[:, [13, 14], 1] = 250 - lift[:, None]                      # elbows
    P[:, [15, 16], 1] = 300 - lift[:, None] + (wobble(t)[:, None] if wobble else 0)   # wrists (the bar)
    P[:, [13, 15], 0], P[:, [14, 16], 0] = 100, 120
    P[:, 11, 0] += 60 * hip_cycle(t)                             # torso swings forward: hip angle changes
    V = np.zeros((n, 33))
    V[:, [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]] = 1.0  # the joints we draw; the rest unseen
    return P, V


def test_reps_any_movement_and_holds():
    from spotter.analyse.reps import track
    fps = 30
    cycle = lambda t: (1 - np.cos(2 * np.pi * t / 3.0)) / 2      # a rep every 3 s
    P, V = _pose(30 * fps, fps, cycle)
    reps = track(P, V, fps)
    assert 9 <= len(reps) <= 10
    assert all(abs(r["drive"] / fps % 3.0 - 0.75) < 0.1 for r in reps)   # rising fastest mid-way up
    still = lambda t: np.zeros_like(t)
    P, V = _pose(30 * fps, fps, still)
    assert track(P, V, fps) == []


def test_recognition_names_known_and_admits_unknown():
    from spotter.analyse.exercises import Library
    base = dict(tilt=10, lean=0.0, lean_r=0.02, hip=170, knee=170, elbow=170, shoulder=20, seated=1.0, bh_r=0.05, wrist_r=0.2, cx_r=0.0,
                tilt_r=5, hip_r=5, knee_r=5, elbow_r=5, shoulder_r=5)
    hinge = dict(base, lean=0.35, lean_r=0.35, hip=120, hip_r=60, bh_r=0.3)
    row = dict(base, lean=0.45, lean_r=0.05, hip=120, elbow_r=70, shoulder_r=40, wrist_r=0.7)
    curl = dict(base, elbow=90, elbow_r=120, wrist_r=0.9)
    rowing = dict(base, seated=0.3, knee=100, knee_r=90, hip_r=40, elbow_r=60)
    lib = Library([("deadlift", ("a", 0), hinge), ("deadlift", ("b", 0), dict(hinge, hip_r=70)),
                   ("curl", ("c", 0), curl)])
    assert lib.name(dict(hinge, hip_r=65))[0] == "deadlift"
    assert lib.name(dict(curl, elbow_r=110))[0] == "curl"
    assert lib.name(row)[0] != "deadlift"                         # held lean + arms pulling ≠ a hinge
    assert lib.name(rowing)[0] == "unknown"                       # never labelled → honest unknown
    assert Library([]).name(curl)[0] == "unknown"
