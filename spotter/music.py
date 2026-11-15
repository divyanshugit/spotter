"""BPM, beats, downbeats, energy, drop detection (librosa) + 60 s window choice (pure)."""
import numpy as np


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
