"""Song analysieren: Tempo, Schlaege, Halbschlaege, Taktanfaenge, Kicks, Energie je Schlag -> beats.json

    python3 music.py SONG.mp4 [beats.json]

Die Schlaege kommen aus der StarEdit-Musikanalyse und werden auf den Anfang des hoerbaren Anschlags
(Onset) geschoben: Schnitt auf dem Bild, in dem der Schlag beginnt (Regel 4)."""
import json, os, subprocess, sys
import numpy as np
from scipy.signal import find_peaks
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'staredit'))
from staredit.analysis.audio import analyze_music


def snap(t, onsets, tol):
    if not len(onsets):
        return t
    j = int(np.argmin(np.abs(onsets - t)))
    return float(onsets[j]) if abs(onsets[j] - t) <= tol else t


def fine_onsets(path, sr=22050, hop=128, n=1024):
    """Anschlaege fein (5,8 ms): spektraler Fluss, Spitzen = Beginn des Schlags."""
    d = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', str(sr), '-f', 's16le', '-'], capture_output=True).stdout
    x = np.frombuffer(d, np.int16).astype(np.float32) / 32768
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::hop] * np.hanning(n)
    logm = np.log1p(200 * np.abs(np.fft.rfft(fr, axis=1)))
    flux = np.maximum(np.diff(logm, axis=0), 0).sum(1)
    flux = (flux - np.median(flux)) / (np.std(flux) + 1e-9)
    pk, _ = find_peaks(flux, height=1.0, distance=int(0.06 * sr / hop))
    t = (pk + 1) * hop / sr + n / 2 / sr
    return t, flux[pk]


def main():
    song = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'beats.json')
    m = analyze_music(song)
    on, on_s = fine_onsets(song)
    beats = [snap(b, on, 0.04) for b in m['beats']]
    half = [snap(0.5 * (a + b), on, 0.04) for a, b in zip(beats[:-1], beats[1:])]
    c = m['curve']
    t = np.array(c['t'])
    en = np.array(c['energy'])
    per_beat = [float(en[(t >= a) & (t < b)].mean()) for a, b in zip(beats[:-1], beats[1:])]
    peaks = [round(beats[i], 3) for i in range(1, len(per_beat) - 1) if per_beat[i] >= max(per_beat[i - 1], per_beat[i + 1]) and per_beat[i] > np.percentile(per_beat, 75)]
    res = dict(song=os.path.basename(song), duration=m['duration'], bpm=m['bpm'],
               beats=[round(b, 3) for b in beats], halfbeats=[round(b, 3) for b in half],
               downbeats=[round(snap(b, on, 0.04), 3) for b in m['downbeats']],
               strength=[round(float(s), 2) for s in m['beat_strength']],
               kicks=[round(snap(k, on, 0.03), 3) for k in m['kicks']],
               onsets=[round(float(o), 3) for o in on], onset_strength=[round(float(v), 2) for v in on_s], energy_per_beat=[round(e, 3) for e in per_beat],
               peaks=peaks, drops=m.get('drops', []))
    json.dump(res, open(out, 'w'), indent=1)
    print('BPM', res['bpm'], '| Schlaege', len(beats), '| Taktanfaenge', res['downbeats'], '| Spitzen', peaks, '| Drops', res['drops'])
    print('Schlaege', res['beats'])


if __name__ == '__main__':
    main()
