"""Qualitätsprüfung eines gerenderten Edits. Misst das Video selbst (nicht den Plan):
Schwarzbilder, Standbilder, Flackern, sichtbare Ränder, Wackel-Stärke, Ruckeln, Farbsprünge an Schnitten, Schnitte neben
dem Takt, Überladung (Effektarten, Übergänge je Sekunde), Überschärfe, Gesicht verloren, Ton (Länge, Übersteuerung).
Jeder Befund nennt Messwert, Grenze und Stelle; der Agent leitet daraus Korrekturen ab."""
import subprocess

import numpy as np
import cv2

from .. import model, timemap


def _decode(path, width=180, fps=30):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height', '-of', 'csv=p=0', path],
                       capture_output=True, text=True).stdout.strip().split(',')
    w0, h0 = int(r[0]), int(r[1])
    h = int(round(width * h0 / w0 / 2)) * 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', 'fps=%d:start_time=0,scale=%d:%d:flags=area' % (fps, width, h),
                          '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    n = len(raw) // (width * h * 3)
    return np.frombuffer(raw[:n * width * h * 3], np.uint8).reshape(n, h, width, 3), (w0, h0)


def _find(code, sev, msg, measured, limit, where=None, shots=None, fix=None):
    return {'code': code, 'severity': sev, 'message': msg, 'measured': measured, 'limit': limit, 'where': where or [], 'shots': shots or [],
            'fix': fix}


def check(project, video_path, plan=None, style=None, export_report=None, fps=30, analyses=None, intentional=None,
          project_dir=None):
    """intentional: Befund-Arten, die gewollt sind (z. B. Schwarzbilder und Blitze einer übertragenen Vorlage)"""
    frames, (W0, H0) = _decode(video_path, 180, fps)
    n = len(frames)
    findings = []
    if n == 0:
        return {'score': 0, 'findings': [_find('no_video', 'error', 'Video nicht lesbar', 0, 1)], 'frames': 0}
    style = style or (plan or {}).get('style') or {}
    lab = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32) for f in frames])
    L = lab[..., 0].mean(axis=(1, 2)) * 100 / 255.0
    ab = lab[..., 1:].mean(axis=(1, 2)) - 128
    g = frames.mean(axis=3).astype(np.float32)
    diff = np.concatenate([[0.0], np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))])
    vt = next((t for t in project['tracks'] if t.get('ai_role') == 'video'), None) or next((t for t in project['tracks'] if t['kind'] == 'video'), None)
    clips = sorted(vt['clips'], key=lambda c: c['start']) if vt else []
    cut_f = [int(round(c['start'] * fps)) for c in clips[1:]]
    trans = {int(round(c['start'] * fps)): (c.get('transition_in') or {}).get('type') for c in clips[1:]}
    near_cut = np.zeros(n, bool)
    for cf in cut_f:
        near_cut[max(0, cf - 6):min(n, cf + 7)] = True

    def shot_of(i):
        t = i / fps
        for k, c in enumerate(clips):
            if c['start'] <= t < model.clip_end(c):
                return k + 1
        return None
    # 1 Schwarzbilder
    intended = set()
    for cf, ty in trans.items():
        if ty in ('dip', 'fade_black'):
            intended.update(range(cf - 8, cf + 9))
    black = [i for i in range(n) if L[i] < 2.5 and i not in intended]
    if black:
        findings.append(_find('black_frames', 'error', '%d ungewollte Schwarzbilder' % len(black), len(black), 0,
                              [round(i / fps, 2) for i in black[:20]], sorted({shot_of(i) for i in black if shot_of(i)}), 'borders'))
    # 2 Standbilder (mehrere gleiche Bilder hintereinander)
    frozen, run = [], 0
    for i in range(1, n):
        run = run + 1 if diff[i] < 0.12 and L[i] > 3 else 0
        if run == 5:
            frozen.append(i - 4)
    if frozen:
        findings.append(_find('frozen', 'warn', '%d Stellen stehen still (≥ 5 gleiche Bilder)' % len(frozen), len(frozen), 0,
                              [round(i / fps, 2) for i in frozen[:12]], sorted({shot_of(i) for i in frozen if shot_of(i)}), 'interp'))
    # 3 Flackern außerhalb von Schnitten/Blitzen
    flick = [i for i in range(2, n - 1) if abs(L[i] - L[i - 1]) > 14 and abs(L[i + 1] - L[i - 1]) < 6 and not near_cut[i]]
    if len(flick) > 2:
        findings.append(_find('flicker', 'warn', 'Helligkeit flackert an %d Stellen' % len(flick), len(flick), 2,
                              [round(i / fps, 2) for i in flick[:12]], sorted({shot_of(i) for i in flick if shot_of(i)}), 'flash'))
    # 4 Ränder: exakt über die Geometrie (deckt jeder Clip zu jeder Zeit das ganze Bild?) ...
    from ..compositor import Renderer
    rr = Renderer(project, scale=0.25)
    cov = []
    for k, c in enumerate(clips):
        if c.get('kind') != 'media' or c.get('fit', 'cover') != 'cover' or c.get('object3d'):
            continue
        med = project['media'].get(c['media']) or {}
        crop = med.get('crop')
        sw, shh = (crop[2], crop[3]) if crop else (med.get('width', 1), med.get('height', 1))
        steps = max(4, int(c['dur'] * 15))
        worst = 1.0
        for j in range(steps + 1):
            t = c['dur'] * j / steps
            worst = max(worst, rr.cover_factor(c, t, sw, shh, med))
        if worst > 1.002:
            cov.append((k + 1, round(worst, 3)))
    cap = []
    for k, c in enumerate(clips):
        bands = ((analyses or {}).get(c.get('media')) or {}).get('captions') or []
        if not bands or c.get('kind') != 'media':
            continue
        med = project['media'].get(c['media']) or {}
        crop = med.get('crop')
        sw, shh = (crop[2], crop[3]) if crop else (med.get('width', 1), med.get('height', 1))
        seen = 0.0
        for j in range(9):
            t = c['dur'] * j / 8
            ts = timemap.src_time(c, t)
            vis_b = [b for b in bands if len(b) < 4 or b[2] - 0.2 <= ts <= b[3] + 0.2]
            if not vis_b:
                continue
            M, _ = rr.matrix(c, t, sw, shh, med)
            Mi = np.linalg.inv(M)
            xs, ys = [], []
            for cx_, cy_ in ((0, 0), (rr.W, 0), (0, rr.H), (rr.W, rr.H)):
                q = Mi @ np.array([cx_, cy_, 1.0])
                xs.append(q[0] / q[2] / sw)
                ys.append(q[1] / q[2] / shh)
            y_top, y_bot = min(ys), max(ys)
            for b in vis_b:
                if len(b) >= 6 and (b[4] >= max(xs) or b[5] <= min(xs)):
                    continue                                   # waagerecht außerhalb des Ausschnitts
                seen = max(seen, min(y_bot, b[1]) - max(y_top, b[0]))
        if seen > 0.004:
            cap.append((k + 1, round(seen, 3)))
    if cap:
        findings.append(_find('captions', 'error', 'eingeblendete Schrift der Quelle sichtbar in %d Szenen' % len(cap), cap, 0,
                              shots=[s for s, _ in cap], fix='borders'))
    if cov:
        findings.append(_find('borders', 'error', 'Clip deckt das Bild nicht ganz (Ränder) in %d Szenen' % len(cov), cov, 'Zoom-Faktor 1.0',
                              shots=[s for s, _ in cov], fix='borders'))
    # ... und im Bild: gleichmäßig schwarze Kante bei hellem Inneren (z. B. durch Übergänge)
    border_hits = []
    open_bg = []                                         # gewollt freier Hintergrund: 3D-Würfel-Übergänge, 3D-Objekte
    for tr_ in project.get('tracks', []):
        for c_ in tr_.get('clips', []):
            ti = c_.get('transition_in') or {}
            if ti.get('type') == 'cube':
                d_, al = float(ti.get('dur', 0.4)), float(ti.get('align', 0.5))
                open_bg.append((c_['start'] - d_ * al, c_['start'] + d_ * (1 - al)))
            if isinstance(c_.get('object3d'), dict):
                open_bg.append((c_['start'], c_['start'] + c_['dur']))
    for i in range(0, n, 2):
        if any(a_ - 0.5 / fps <= i / fps <= b_ + 0.5 / fps for a_, b_ in open_bg):
            continue
        f = g[i]
        inner = f[6:-6, 6:-6].mean()
        if inner < 25:
            continue
        for strip in (f[:, :2], f[:, -2:], f[:2], f[-2:]):
            if strip.mean() < 1.0 and strip.std() < 0.8:
                border_hits.append(i)
                break
    if len(border_hits) > 1 and not cov:
        # Geometrie deckt das Bild: die schwarze Kante ist Bildinhalt (dunkle Stelle), kein Rand
        findings.append(_find('black_edges', 'info', 'sehr dunkle Bildkante in %d Bildern (Bildinhalt, kein Rand)' % len(border_hits),
                              len(border_hits), 1, [round(i / fps, 2) for i in border_hits[:12]], sorted({shot_of(i) for i in border_hits if shot_of(i)})))
    # abgesoffene Tiefen: großer Anteil rein schwarzer Pixel in Bildern, die nicht absichtlich schwarz sind
    crushed = []
    for i in range(0, n, 3):
        if L[i] < 4:
            continue
        frac = float((frames[i].max(axis=2) < 4).mean())
        crushed.append((i, frac))
    if crushed:
        fr = np.array([f for _, f in crushed])
        if np.median(fr) > 0.08 or np.percentile(fr, 90) > 0.2:
            bad = [i for i, f in crushed if f > 0.15]
            findings.append(_find('crushed_blacks', 'warn', 'Tiefen saufen ab: im Schnitt %.0f %% reines Schwarz' % (100 * np.median(fr)),
                                  round(float(np.median(fr)), 3), 0.08, [round(i / fps, 2) for i in bad[:12]],
                                  sorted({shot_of(i) for i in bad if shot_of(i)}), 'shadows'))
    # 5 Wackel-Stärke (hochfrequenter Anteil der globalen Bewegung), in Exportpixeln
    win = cv2.createHanningWindow((g.shape[2], g.shape[1]), cv2.CV_32F)
    sh = []
    for i in range(1, n):
        if near_cut[i]:
            sh.append((0.0, 0.0))
            continue
        (dx, dy), _ = cv2.phaseCorrelate(g[i - 1], g[i], win)
        sh.append((dx, dy))
    sh = np.array(sh)
    if len(sh) > 8:
        k = np.ones(5) / 5
        hp = sh - np.stack([np.convolve(np.pad(sh[:, j], 2, mode='edge'), k, mode='valid') for j in (0, 1)], 1)
        jitter = float(np.sqrt((hp ** 2).sum(axis=1)).mean()) * (W0 / 180.0)
        limit = 2.0 + 14.0 * style.get('shake', 0.3) * style.get('shake_density', 0.4) * 2
        if jitter > limit:
            findings.append(_find('shake_strong', 'warn', 'Wackeln stärker als für den Stil gewollt (%.1f px)' % jitter, round(jitter, 2),
                                  round(limit, 2), fix='shake'))
    # 6 Ruckeln: Wechsel-Unruhe der Bildänderung je Szene – nur in ruhigen Bildern (übertragene Effekte der Vorlage wie
    # Blitze, Schwarzbilder, Unschärfe-Stöße und Kamerastöße ändern das Bild absichtlich sprunghaft)
    calm = np.ones(n, bool)
    xf = (project.get('transfer') or {}).get('file')
    if xf and project_dir:
        try:
            import json as _json
            import os as _os
            with open(_os.path.join(project_dir, xf), encoding='utf-8') as fh:
                xp = _json.load(fh)
            r = float(fps) / float(xp['fps'])
            for i in range(xp['n']):
                cam = xp['cam'][i]
                eff = (xp['dark'][i] or str(i) in (xp.get('bars') or {}) or (xp.get('fx') or [0] * xp['n'])[i] >= 0.5
                       or min(xp['rel'][i]) < 0.9 or abs(cam[0]) + abs(cam[1]) > 0.01 or abs(cam[2] - 1) > 0.01 or abs(cam[3]) > 1)
                if eff:
                    calm[max(0, int((i - 1) * r)):min(n, int((i + 2) * r) + 1)] = False
        except (OSError, ValueError, KeyError):
            pass
    judder = []
    for k, c in enumerate(clips):
        a, b = int(c['start'] * fps) + 3, int(model.clip_end(c) * fps) - 3
        idx = [i for i in range(a, b - 1) if i + 1 < n and calm[i] and calm[i + 1]]
        d = diff[a:b]
        if len(idx) > 8 and diff[idx].mean() > 0.8:
            u = float(np.abs(diff[[i + 1 for i in idx]] - diff[idx]).mean() / (diff[idx].mean() + 1e-6))
            if u > 0.55:
                judder.append((k + 1, round(u, 2)))
    if judder:
        findings.append(_find('judder', 'warn', 'ungleichmäßige Bewegung in %d Szenen' % len(judder), judder, 0.55,
                              shots=[j[0] for j in judder], fix='interp'))
    # 7 Farbsprünge an harten Schnitten
    jumps = []
    for cf, ty in trans.items():
        if ty in ('flash', 'dip', 'fade_black', 'fade_white') or cf < 2 or cf + 2 >= n:
            continue
        dl = abs(L[cf + 1] - L[cf - 2])
        dab = float(np.linalg.norm(ab[cf + 1] - ab[cf - 2]))
        if dl > 22 or dab > 14:
            jumps.append((round(cf / fps, 2), round(float(dl), 1), round(dab, 1)))
    if len(jumps) > max(1, len(cut_f) // 5) and style.get('smooth', 0.5) > 0.4:
        findings.append(_find('color_jump', 'warn', 'große Farb-/Helligkeitssprünge an %d Schnitten' % len(jumps), jumps[:8], 'ΔL ≤ 22, Δab ≤ 14',
                              [j[0] for j in jumps], fix='color'))
    # 8 Schnitte neben dem Takt
    beats = [m['t'] for m in project.get('markers', []) if m['kind'] in ('beat', 'downbeat', 'drop')]
    if beats and cut_f:
        off = [round(cf / fps, 3) for cf in cut_f if min(abs(cf / fps - b) for b in beats) > 1.5 / fps]
        if off:
            findings.append(_find('off_beat', 'info' if len(off) <= 1 else 'warn', '%d Schnitte nicht auf einem Schlag' % len(off), len(off), 0, off,
                                  fix='cuts'))
    # 9 Überladung
    types = set(e['type'] for e in project.get('grade', []))
    for tr in project['tracks']:
        for c in tr['clips']:
            types.update(e['type'] for e in c.get('effects', []) if e['type'] not in ('color_match',))
    accent = types & {'flash', 'rgb_split', 'glitch', 'light_leak', 'shake', 'chromatic_aberration', 'particles', 'zoom_blur'}
    n_tr = sum(1 for t in trans.values() if t)
    dur = n / fps
    budget = style.get('budget', 4)
    if len(accent) > budget or n_tr / max(dur, 1) > 1.2:
        findings.append(_find('overload', 'warn', 'viele Akzent-Effekte (%d Arten) / Übergänge (%.1f je s)' % (len(accent), n_tr / max(dur, 1)),
                              [len(accent), round(n_tr / max(dur, 1), 2)], [budget, 1.2], fix='overload'))
    # 10 Überschärfe (Ringe an Kanten): Anteil sehr starker Hochfrequenz
    hf = []
    for i in range(0, n, max(1, n // 30)):
        f = g[i]
        hf.append(float(np.abs(f - cv2.GaussianBlur(f, (0, 0), 1.0)).mean()))
    hfm = float(np.median(hf)) if hf else 0.0
    if hfm > 7.5:
        findings.append(_find('oversharp', 'warn', 'Bild wirkt überschärft (Hochfrequenz %.1f)' % hfm, round(hfm, 2), 7.5, fix='sharpen'))
    # 11 Ton
    if export_report:
        a = export_report.get('audio') or {}
        if a and a.get('peak_before_limiter', 0) > 1.05:
            findings.append(_find('audio_peak', 'info', 'Ton war zu laut und wurde begrenzt', a['peak_before_limiter'], 1.0))
        if abs(export_report.get('duration', dur) - model.project_duration(project)) > 0.06:
            findings.append(_find('duration', 'error', 'Videolänge passt nicht zum Projekt', export_report.get('duration'), model.project_duration(project)))
    if intentional:
        findings = [f for f in findings if f['code'] not in intentional]
    sev = {'error': 18, 'warn': 7, 'info': 1}
    score = max(0, 100 - sum(sev[f['severity']] for f in findings))
    return {'score': score, 'frames': n, 'findings': findings,
            'stats': {'brightness_median': round(float(np.median(L)), 1), 'cuts': len(cut_f), 'transitions': n_tr, 'effect_types': sorted(types),
                      'jitter_px': round(float(np.sqrt((hp ** 2).sum(axis=1)).mean()) * (W0 / 180.0), 2) if len(sh) > 8 else None,
                      'highfreq': round(hfm, 2)}}


def summary_de(rep):
    if not rep['findings']:
        return 'Prüfung: %d/100, keine Auffälligkeiten.' % rep['score']
    lines = ['Prüfung: %d/100' % rep['score']]
    for f in rep['findings']:
        lines.append('- %s (gemessen %s, Grenze %s)%s' % (f['message'], f['measured'], f['limit'],
                                                          ' bei ' + ', '.join('%.2f s' % w for w in f['where'][:5]) if f['where'] and isinstance(f['where'][0], (int, float)) else ''))
    return '\n'.join(lines)
