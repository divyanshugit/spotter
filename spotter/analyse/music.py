"""BPM, beats, downbeats, energy, drop detection (librosa) + 60 s window choice (pure).
"""
import json
from hashlib import sha1
from pathlib import Path

import numpy as np

from spotter.analyse.video import file_hash
from spotter.core import config as C


def analyze_track(path):
    import librosa
    y, sr = librosa.load(path, sr=22050, mono=True)
    dur = len(y) / sr
    oenv = librosa.onset.onset_strength(y=y, sr=sr)
    _, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, units="frames")
    beats = np.asarray(beats, int)
    if len(beats) < 8:
        raise RuntimeError("could not find a steady beat in the music track")
    bt = librosa.frames_to_time(beats, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    edges = list(beats) + [len(rms)]
    E = np.array([rms[edges[i]:max(edges[i] + 1, edges[i + 1])].mean() for i in range(len(beats))])
    E = E / (E.max() + 1e-9)
    phase = int(np.argmax([oenv[beats[p::4]].mean() for p in range(4)]))
    best, drop_i = -np.inf, phase
    for i in range(phase, len(bt), 4):
        if i < 8 or bt[i] < 10 or bt[i] > dur - 10:
            continue
        after, before = E[i:i + 16].mean(), E[max(0, i - 16):i].mean()
        s = (after - before) + 0.5 * after
        if s > best:
            best, drop_i = s, i
    return dict(file=str(path), duration=round(dur, 3), beats=np.round(bt, 4).tolist(), phase=phase,
                energy=np.round(E, 3).tolist(), drop=round(float(bt[drop_i]), 4))


def load_track(path):
    """Cached analyze_track (keyed by the file's hash)."""
    p = Path(C.CACHE) / f"music_{file_hash(path)}.json"
    if p.exists():
        return json.loads(p.read_text())
    p.parent.mkdir(exist_ok=True)
    tr = analyze_track(path)
    p.write_text(json.dumps(tr))
    return tr


def choose_window(track, length=60.0, from_start=False):
    """Pick the window (snapped to a downbeat) with the drop ~45% in; fit a constant beat grid."""
    bt = np.asarray(track["beats"])
    db = bt[track["phase"]::4]
    dur = track["duration"]
    L = min(length, dur - 0.05)
    if from_start:
        start = db[0]
    else:
        target = min(max(track["drop"] - 0.45 * L, 0.0), dur - L)
        prior = db[db <= target + 1e-6]
        start = prior[-1] if len(prior) else db[0]
    L = min(L, dur - start)
    sel = bt[(bt >= start - 1e-3) & (bt <= start + L + 1.0)]
    if len(sel) >= 4:
        beat, _ = np.polyfit(np.arange(len(sel)), sel, 1)
    else:
        beat = float(np.median(np.diff(bt)))
    n = int((L + 1e-6) // beat)
    n = n // 4 * 4 if n >= 8 else n
    drop_beat = int(round((track["drop"] - start) / beat / 4)) * 4
    return dict(file=track["file"], start=round(float(start), 4), duration=round(n * float(beat), 6),
                bpm=60.0 / float(beat), n_beats=n, drop_beat=max(0, min(drop_beat, n)))


def accents(path, start, beat, n_beats, sub=2):
    """Beat analyzer: what the music actually does at each grid slot (beats and eighths).
    Percussive part only (HPSS) → kick (low band) and snare/clap (mid-high band) onset strength,
    sampled ±35 ms around each slot, normalised 0..1. Returns per-slot dicts + a combined `hit` weight
    (strong kick/snare/downbeat ≈ 1, quiet off-beat ≈ 0) that sync uses to place drives on real hits."""
    import librosa

    key = Path(C.CACHE) / f"accents_{sha1(f'{path}{start:.4f}{beat:.6f}{n_beats}{sub}'.encode()).hexdigest()[:12]}.json"
    if key.exists():
        return json.loads(key.read_text())
    sr, hop = 22050, 256
    y, _ = librosa.load(path, sr=sr, mono=True, offset=max(0.0, start - 0.2), duration=n_beats * beat + 0.6)
    pad = start - max(0.0, start - 0.2)
    _, yp = librosa.effects.hpss(y)
    S = np.abs(librosa.stft(yp, hop_length=hop))
    f = librosa.fft_frequencies(sr=sr)

    def band(lo, hi):
        e = np.maximum(0, np.diff(np.log1p(S[(f >= lo) & (f < hi)]).sum(0), prepend=0))
        return e / (np.percentile(e, 98) + 1e-9)
    kick, snare, full = band(30, 150), band(1500, 6000), band(30, 11000)
    out, w = [], max(1, int(0.035 * sr / hop))
    for k in range(n_beats * sub):
        t = k * beat / sub
        i = int((t + pad) * sr / hop)
        sl = slice(max(0, i - w), i + w + 1)
        kk, ss, ff = (float(np.clip(x[sl].max(), 0, 1)) if len(x[sl]) else 0.0 for x in (kick, snare, full))
        pos = k % (4 * sub)
        metric = 1.0 if pos == 0 else 0.8 if pos % sub == 0 and pos // sub == 2 else 0.6 if pos % sub == 0 else 0.3
        hit = float(np.clip(0.45 * max(kk, ss) + 0.25 * ff + 0.30 * metric, 0, 1))
        out.append(dict(t=round(t, 4), kick=round(kk, 2), snare=round(ss, 2), full=round(ff, 2), hit=round(hit, 3)))
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps(out))
    return out


def beat_map(acc, sub=2, bars_per_line=2):
    """Compact text view: one char per eighth. K kick · S snare · X both · + accent · . quiet. '|' = bar."""
    lines, row = [], ""
    for k, a in enumerate(acc):
        if k % (4 * sub) == 0:
            if k and (k // (4 * sub)) % bars_per_line == 0:
                lines.append(row)
                row = ""
            row += f"{k // sub:>3} |"
        kk, ss = a["kick"] > 0.45, a["snare"] > 0.45
        row += "X" if kk and ss else "K" if kk else "S" if ss else "+" if a["full"] > 0.4 else "."
    return lines + [row]
