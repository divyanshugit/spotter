import numpy as np
import pytest

from spotter import activity as A
from spotter import candidates as K
from spotter import edl as E
from spotter.music import choose_window
from spotter.planner import pattern, plan
from spotter.revise import set_clip, swap


def fake_pool(n=60, sources=3):
    rng = np.random.default_rng(0)
    pool = []
    for i in range(n):
        t = 20.0 + (i // sources) * 15
        pool.append(dict(id=f"c{i + 1}", source=f"v{i % sources}.mp4", t=t, bounds=[t - 4, t + 4], limit=[0, 2000],
                         reps=4, signal="hip_y", fps=60, score=float(rng.uniform(.4, .9)), activity=float(rng.uniform(.3, 1)),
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
    for (a, nf), c in zip(E.frame_bounds(edl), edl["clips"]):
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


def test_reps_and_scoring_synthetic():
    fps, n = 10, 600
    t = np.arange(n) / fps
    hip = 2 + 0.3 * np.sin(2 * np.pi * t / 2.5)                  # a rep every 2.5 s
    pk = A.reps(hip, fps)
    assert 20 <= len(pk) <= 26 and A.rep_clarity(pk) > 0.8
    act = np.where((t > 10) & (t < 40), 0.8, 0.05)
    assert A.sets(act, fps) == [(101, 400)]
    an = dict(sample_fps=fps, n=n, meta=dict(duration=60.0, fps=60), cuts=[30.0],
              activity=act.tolist(), visibility=[0.95] * n, sharpness=[100.0] * n, motion=[0.001] * n,
              luma=[120.0] * n, hip_y=hip.tolist(), wrist_y=[0.0] * n, cx=[.5] * n, cy=[.5] * n, bw=[.3] * n, bh=[.8] * n)
    cands = K.propose(an, np.zeros((n, 24), np.float32), "v.mp4")
    assert cands and all(11.5 <= c["t"] <= 38.5 and abs(c["t"] - 30) >= 1.5 for c in cands)
    assert all(0.5 < c["score"] <= 1 for c in cands)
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
    from spotter.planner import punch_ins
    a = dict(source="v.mp4", size="medium", subject_h=0.6, zoom=1.0, why="")
    b = dict(a)
    punch_ins([a, b])
    assert a["zoom"] == 1.0 and 1.1 <= b["zoom"] <= 1.3 and b["subject_h"] * b["zoom"] <= 0.92 + 1e-9


@pytest.mark.parametrize("fx", [{"freeze": 1}, {"rewind": True}, {"freeze": 1, "rewind": True}, {"punch": 0.4}])
def test_fx_keep_timing(fx):
    from spotter.edl import set_inout, source_span
    edl, _ = make_edl()
    bl = E.beat_len(edl)
    c = edl["clips"][5]
    c["fx"] = fx
    set_inout(c, bl)
    assert abs(source_span(c, bl) - c["beats"] * bl) < 2e-3
    assert [p for p in E.problems(edl) if "exercise" not in p and "source" not in p] == []
