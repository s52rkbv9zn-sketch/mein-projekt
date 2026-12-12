"""Bewegung je Quellbild (30 fps Original, weißer Hintergrund): mittlere Differenz 200 px breit + Gesicht gefunden"""
import sys, subprocess, json, numpy as np
S = sys.argv[1]
faces = json.load(open(S + '/felixedit/clips120_v4/faces.json'))
res = {}
for c in ['felix_a', 'felix_b', 'felix_c1', 'felix_c2', 'felix_c3']:
    p = S + '/felixedit/clips/%s.mp4' % c
    b = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-vf', 'scale=200:262:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True).stdout
    F = np.frombuffer(b, np.uint8).reshape(-1, 262, 200).astype(np.float32)
    d = np.concatenate([[0], np.abs(np.diff(F, axis=0)).reshape(len(F) - 1, -1).mean(1)])
    res[c] = d.tolist()
    f = faces[c]
    print(c, len(F), 'Gesicht', len(f['t']), 'found', sum(f['found']) if isinstance(f['found'], list) else f['found'])
    # 0.1-s-Mittel als Zeile
    k = 3
    row = [d[i:i + k].mean() for i in range(0, len(d), k)]
    print('  ' + ' '.join('%4.1f' % x for x in row))
json.dump(res, open(S + '/v16/src/motion.json', 'w'))
