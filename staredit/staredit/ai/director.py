"""KI-Regisseur: plant ein Edit aus Analyse + Stil und baut es als echte Timeline (über die Werkzeug-API).

Ablauf: Song-Ausschnitt -> Abschnitte mit Intensität -> Schnittpunkte auf Schlägen (gewichtet, nicht jeder Schlag)
-> Clip-Auswahl (Qualität, Bewegung passend zur Musik, Gesicht, Abwechslung, nie zweimal derselbe Clip hintereinander)
-> Velocity (Zeitlupe, Tempo-Rampen) -> Kamera (Gesicht mittig, Dauer-Zoom, Zoom-Stöße, Shakes auf Akzenten)
-> Bewegungsunschärfe -> Übergänge je Schnitt -> Akzent-Effekte (im Budget) -> Coloring (Angleichen + Look).
Bei Änderungen werden nur die betroffenen Stufen und Szenen neu berechnet; der Rest bleibt unverändert."""
import copy
import math
import random

import numpy as np

from .. import combo as combo_mod
from .. import anim, model, timemap
from ..effects import base as fxb
from ..analysis.audio import beat_grid
from . import coloring, styles as styles_mod

ALL_STAGES = ('segment', 'cuts', 'clips', 'velocity', 'motion', 'transitions', 'effects', 'color')


class Director:
    def __init__(self, session, analyses, music, opts):
        self.s = session
        self.p = session.p
        self.an = analyses                       # {media_id: Clip-Analyse}
        self.music = music
        self.opts = opts
        self.fps = self.p['settings']['fps']
        self.log = []
        self.face_cache = {}

    def note(self, msg):
        self.log.append(msg)

    # ------------------------------------------------------------------ Song-Ausschnitt & Abschnitte
    def _segment(self, plan):
        m = self.music
        D = self.opts.get('duration') or min(m['duration'], 15.0 if self.opts.get('short', True) else 30.0)
        D = min(D, m['duration'])
        downs = np.array(m['downbeats']) if m['downbeats'] else np.array(m['beats'])
        if m['duration'] <= D + 0.5 or self.opts.get('cuts') is not None:
            t0 = 0.0                                                   # Tonspur der Vorlage: von vorn, wie die Vorlage
        else:
            drops = sorted(m['drops'], key=lambda d: -d['strength'])
            if drops:
                drop = drops[0]['t']
                want = drop - 0.4 * D
                cand = downs[(downs >= 0) & (downs <= m['duration'] - D)]
                t0 = float(cand[np.argmin(np.abs(cand - want))]) if len(cand) else max(0.0, want)
                self.note('Song-Ausschnitt um den Drop bei %.1f s gelegt' % drop)
            else:
                curve = m['curve']
                ts, en = np.array(curve['t']), np.array(curve['energy'])
                best, t0 = -1, 0.0
                for d in downs:
                    if d + D > m['duration']:
                        break
                    sel = (ts >= d) & (ts < d + D)
                    sc = en[sel].mean() if sel.any() else 0
                    if sc > best:
                        best, t0 = sc, float(d)
                self.note('kein klarer Drop: lautester Ausschnitt gewählt')
        t1 = min(m['duration'], t0 + D)
        beats_after = [b for b in m['beats'] if abs(b - t1) < 0.35]
        if self.opts.get('cuts') is None and beats_after and abs(beats_after[0] - t1) > 0.02 and beats_after[0] <= m['duration']:
            t1 = beats_after[0]                                        # Ende auf einen Schlag (nicht bei Vorlagen-Länge)
        plan['song_in'] = round(t0, 3)
        plan['duration'] = round(t1 - t0, 3)
        plan['bpm'] = m['bpm']
        D = plan['duration']
        secs = []
        for s in m['sections']:
            a, b = max(s['start'], t0) - t0, min(s['end'], t1) - t0
            if b - a > 0.2:
                secs.append({'start': round(a, 3), 'end': round(b, 3), 'label': s.get('label', 'verse'), 'energy': s['energy']})
        drops = [d['t'] - t0 for d in m['drops'] if t0 + 0.5 < d['t'] < t1 - 0.5]
        plan['drops'] = [round(d, 3) for d in drops]
        if drops:
            d0 = drops[0]
            new = []
            for s in secs:
                if s['start'] < d0 < s['end'] and d0 - s['start'] > 0.5 and s['end'] - d0 > 0.5:
                    new.append(dict(s, end=round(d0, 3)))
                    new.append(dict(s, start=round(d0, 3), label='drop'))
                else:
                    new.append(s)
            secs = new
        if not secs:
            secs = [{'start': 0.0, 'end': D, 'label': 'verse', 'energy': 0.6}]
        plan['sections'] = secs
        self._intensities(plan)
        self.note('Ausschnitt %.2f-%.2f s des Songs (%.1f s, %.0f BPM)' % (t0, t1, D, m['bpm']))

    def _intensities(self, plan):
        st = plan['style']
        hints = self.opts.get('sections', {})
        d0 = plan['drops'][0] if plan.get('drops') else None
        D = plan['duration']
        for s in plan['sections']:
            base = 0.55 * st['energy'] + 0.45 * min(1.0, s['energy'])
            before = (d0 is not None and s['end'] <= d0 + 0.01) or (d0 is None and s['end'] <= 0.4 * D + 0.01)
            hinted = False
            if before and 'start' in hints:                   # ausdrücklicher Wunsch des Nutzers hat Vorrang vor der Musik
                base = 0.25 * base + 0.75 * hints['start']
                hinted = True
            if not before and 'drop' in hints:
                base = 0.25 * base + 0.75 * hints['drop']
                hinted = True
            if s['label'] == 'drop' and not hinted and not before:
                base = max(base, 0.7 * st['energy'] + 0.3)
            s['intensity'] = round(float(np.clip(base + s.get('boost', 0.0), 0.05, 1.0)), 3)

    def section_at(self, plan, t):
        for s in plan['sections']:
            if s['start'] - 1e-6 <= t < s['end']:
                return s
        return plan['sections'][-1]

    # ------------------------------------------------------------------ Schnitte
    def _cuts(self, plan, rng):
        st = plan['style']
        t0, D = plan['song_in'], plan['duration']
        bd = 60.0 / plan['bpm']
        grid = [(t - t0, w) for t, w in beat_grid(self.music, t0, t0 + D)]
        drops = plan.get('drops', [])
        fixed = self.opts.get('cuts')
        if fixed:                                                      # Schnitte der Vorlage übernehmen (gleiche Tonspur)
            cuts = [0.0]
            for c in sorted(float(c) - t0 for c in fixed):
                c = round(c * self.fps) / self.fps
                if 2.0 / self.fps <= c <= D - 2.0 / self.fps and c - cuts[-1] >= 1.99 / self.fps:
                    cuts.append(round(c, 4))                            # auch Einblendungen von 2 Bildern (Stroboskop-Schnitte)
            cuts.append(round(D, 4))
            plan['shots'] = [{'i': i, 'start': cuts[i], 'end': cuts[i + 1]} for i in range(len(cuts) - 1)]
            self.note('%d Szenen, Schnitte aus der Vorlage übernommen' % len(plan['shots']))
            return
        cuts = [0.0]
        t = 0.0
        while t < D - 0.35:
            sec = self.section_at(plan, t)
            I = sec['intensity']
            sb = st['shot_beats'] * sec.get('shot_factor', 1.0)
            L = float(np.clip(sb * (2.2 - 1.6 * I) * bd, 0.3, 4.5))
            nxt = None
            for d in drops:
                if t + 0.25 < d <= t + 1.6 * L:
                    nxt = d
                    break
            if nxt is None:
                cand = [(tt, w) for tt, w in grid if t + 0.6 * L <= tt <= t + 1.5 * L and tt < D - 0.25]
                if cand:
                    nxt = max(cand, key=lambda c: c[1] - 0.9 * abs(c[0] - t - L) / L + rng.uniform(0, 0.12))[0]
                else:
                    nxt = t + L
            if D - nxt < 0.35:
                break
            nxt = math.floor(nxt * self.fps) / self.fps                   # Schnittbild = floor(t * fps)
            if nxt <= t + 1.0 / self.fps:
                nxt = t + L
            cuts.append(round(nxt, 4))
            t = nxt
        cuts.append(round(D, 4))
        plan['shots'] = [{'i': i, 'start': cuts[i], 'end': cuts[i + 1]} for i in range(len(cuts) - 1)]
        on = sum(1 for c in cuts[1:-1] if any(abs(c - g) <= 1.0 / self.fps for g, _ in grid))
        self.note('%d Szenen, %d von %d Schnitten auf Schlägen' % (len(plan['shots']), on, len(cuts) - 2))

    # ------------------------------------------------------------------ Clip-Auswahl
    def _allowed_media(self):
        persons = [p.lower() for p in self.opts.get('persons') or []]
        out = []
        for mid, a in self.an.items():
            med = self.p['media'].get(mid)
            if not med or med['kind'] not in ('video', 'image'):
                continue
            tags = [t.lower() for t in med.get('tags', {}).get('person', [])]
            if persons and not (set(tags) & set(persons)):
                continue
            out.append(mid)
        return out

    def _safe_rows(self, mid, t0=None, t1=None, x0=0.0, x1=1.0):
        """senkrechter Bereich der Quelle ohne eingeblendete Schrift (Untertitel, Namensleisten, Senderzeichen) im
        Zeitraum t0..t1 der Quelle, soweit sie waagerecht in x0..x1 liegt: (oben, unten) als Anteile"""
        bands = [b for b in (self.an.get(mid) or {}).get('captions') or []
                 if (t0 is None or len(b) < 4 or (b[2] <= t1 + 0.2 and b[3] >= t0 - 0.2))
                 and (len(b) < 6 or (b[4] < x1 and b[5] > x0))]
        top = max([b[1] for b in bands if b[1] <= 0.35] + [0.0])
        bot = min([b[0] for b in bands if b[0] >= 0.65] + [1.0])
        return top, bot

    def _shot_style(self, plan, shot):
        st = copy.deepcopy(plan['style'])
        for k, v in (plan.get('shot_style', {}).get(str(shot['i'])) or {}).items():
            st[k] = v
        return st

    def _speed_plan(self, plan, shot, st, eff_fps, rng):
        if self.opts.get('transfer'):                                  # Tempo der Vorlage-Szene (aus ihrer Bewegung)
            sp = (self.opts.get('ref_speed') or [])
            v = sp[shot['i']] if shot['i'] < len(sp) else 1.0
            d = float(st.get('slowmo', 0.0)) - float(plan['style'].get('slowmo', 0.0))
            if d > 0.1:                                                # Wunsch des Nutzers für diese Szene: Zeitlupe
                f = max(0.4, 1.0 - 4.5 * d)                            # „Zeitlupe“ (+35 %) -> etwa halbes Tempo
                if isinstance(v, list) and v:
                    v = [(t, round(x * f, 3)) for t, x in v]
                else:
                    v = round(float(v or 1.0) * f, 3)
            if isinstance(v, list) and v:
                return {'keys': [{'t': t, 'v': x, 'i': 'easeInOut'} for t, x in v]}, 'velocity'
            v = float(v or 1.0)
            return v, ('slow' if v < 0.95 else 'normal')
        dur = shot['end'] - shot['start']
        sec = self.section_at(plan, shot['start'])
        I = sec['intensity']
        slow = st['slowmo'] * (1.0 - I) * 1.6
        base = 0.5 if slow > 0.55 and dur >= 0.8 else 0.7 if slow > 0.3 else 1.0
        base *= st.get('speed_factor', 1.0)
        # Zufall je Szene fest (gleiche Saat -> gleiche Entscheidung bei jeder Neuberechnung)
        r = random.Random(plan.get('seed', 1) * 1000 + shot['i']).random()
        drops = plan.get('drops', [])
        before_drop = any(0 < d - shot['end'] < 0.05 for d in drops)
        at_drop = any(abs(shot['start'] - d) < 0.05 for d in drops)
        calm = I < 0.45
        if calm and slow > 0.3 and dur >= 0.8 and not before_drop:
            # ruhiger Teil: Zeitlupe mit weichem Abbremsen und Anlaufen statt harter Rampe
            v = 0.45 if eff_fps >= 45 else 0.55
            v *= st.get('speed_factor', 1.0)
            sm = [0.45, 0.0, 0.55, 1.0]
            return {'keys': [{'t': 0.0, 'v': round(v * 1.25, 3), 'i': sm}, {'t': round(dur * 0.5, 4), 'v': round(v, 3), 'i': sm},
                             {'t': round(dur, 4), 'v': round(v * 1.15, 3)}]}, 'slow'
        p_ramp = st['velocity'] * (0.3 + 0.9 * I)
        if (r < p_ramp or before_drop or (at_drop and st['velocity'] > 0.3)) and dur >= 0.5:
            hi = float(np.clip((1.5 + 1.3 * st['velocity']) * st.get('speed_factor', 1.0), 1.1, 3.5))
            lo = 0.3 if eff_fps >= 45 else 0.38
            acc = self._accents(plan, shot)
            mid = (acc[len(acc) // 2] - shot['start']) if acc else dur * 0.55
            mid = float(np.clip(mid, 0.25 * dur, 0.75 * dur))
            S = [0.75, 0.0, 0.25, 1.0]
            if before_drop:                                   # in den Drop hinein beschleunigen
                keys = [{'t': 0.0, 'v': lo * 1.2, 'i': 'expoIn'}, {'t': round(dur, 4), 'v': hi * 1.1}]
            elif at_drop:                                     # Aufprall: schnell rein, dann langsam ausklingen
                keys = [{'t': 0.0, 'v': hi, 'i': 'expoOut'}, {'t': round(dur * 0.45, 4), 'v': lo, 'i': 'easeInOut'}, {'t': round(dur, 4), 'v': lo * 1.6}]
            elif r < p_ramp * 0.5:                            # klassische Velocity: schnell – langsam auf dem Schlag – schnell
                keys = [{'t': 0.0, 'v': hi, 'i': S}, {'t': round(mid, 4), 'v': lo, 'i': S}, {'t': round(dur, 4), 'v': hi * 0.9}]
            else:                                             # langsam anfangen, zum Schnitt hin schneller
                keys = [{'t': 0.0, 'v': lo * 1.3, 'i': [0.6, 0.0, 0.9, 0.4]}, {'t': round(dur, 4), 'v': hi}]
            return {'keys': keys}, 'velocity'
        return float(base), 'slow' if base < 0.95 else 'normal'

    def _clip_flow(self, mid, t0, dur):
        """wie schnell sich das eigene Clip-Bild bei normalem Tempo bewegt (Bildbreiten je 1/30 s)"""
        key = (mid, round(t0, 1))
        cache = self.__dict__.setdefault('_flow_cache', {})
        if key not in cache:
            from ..analysis.video import iter_frames
            from ..analysis.transfer import flow_speed
            med = self.p['media'][mid]
            prev, vals = None, []
            for i, t, f in iter_frames(med['path'], 30, 192, crop=med.get('crop'), start=max(0.0, t0), dur=min(max(dur, 0.6), 1.5)):
                if prev is not None:
                    v = flow_speed(prev, f)
                    if v is not None and v > 1e-5:                       # doppelte Bilder (Bildschirmaufnahme) überspringen
                        vals.append(v)
                prev = f
            cache[key] = float(np.median(vals)) if len(vals) >= 4 else None
        return cache[key]

    def _need_src(self, speed, dur):
        c = model.new_clip('x', 0, dur, 0)
        c['time']['speed'] = speed
        lo, hi = timemap.source_span(c)
        return hi - lo

    def _clips(self, plan, rng, only=None):
        allowed = self._allowed_media()
        if not allowed:
            raise ValueError('keine passenden Clips (Personen-Filter: %s)' % (self.opts.get('persons') or '-'))
        uses = {m: 0 for m in allowed}
        used_ranges = {m: [] for m in allowed}
        for sh in plan['shots']:
            if only is not None and sh['i'] not in only and sh.get('media'):
                uses[sh['media']] = uses.get(sh['media'], 0) + 1
                used_ranges.setdefault(sh['media'], []).append((sh['src_in'], sh['src_in'] + sh.get('src_len', 1.0)))
        prev = [None, None]
        drops = plan.get('drops', [])
        for sh in plan['shots']:
            if only is not None and sh['i'] not in only:
                prev = [prev[1], sh.get('media')]
                continue
            st = self._shot_style(plan, sh)
            dur = sh['end'] - sh['start']
            sec = self.section_at(plan, sh['start'])
            I = sec['intensity']
            is_drop = any(abs(sh['start'] - d) < 0.05 for d in drops)
            best, best_sc = None, -1e9
            nxt_media = None
            if only is not None:
                k = sh['i'] + 1
                nxt_media = plan['shots'][k]['media'] if k < len(plan['shots']) and plan['shots'][k].get('media') else None
            for mid in allowed:
                a = self.an[mid]
                eff = a.get('eff_fps') or (self.p['media'][mid].get('fps') or 30)
                speed, kind = self._speed_plan(plan, sh, st, eff, rng)
                need = self._need_src(speed, dur) + 0.1
                for seg in a.get('segments', []):
                    avail = seg['end'] - seg['start'] - 0.2
                    if a['kind'] == 'video' and avail < need:
                        continue
                    starts = [seg['start'] + 0.1]
                    if a['kind'] == 'video':
                        span = avail - need
                        starts = [seg['start'] + 0.1 + span * f for f in (0.0, 0.25, 0.5, 0.75, 1.0)] if span > 0.2 else starts
                        hl = [h['start'] for h in a.get('highlights', []) if seg['start'] + 0.1 <= h['start'] <= seg['end'] - need - 0.1]
                        starts += hl[:2]
                    for s0 in starts:
                        sc = 1.0 * seg['quality']
                        sc += 0.6 * seg['face_ratio'] * (1.0 if self.opts.get('persons') else 0.6)
                        wf = self._window_face(mid, s0, s0 + need)
                        if wf is not None:                         # Gesicht in genau diesem Ausschnitt, nahe der Mitte
                            sc += 0.9 * (wf - 0.5)                 # (Hauptperson; Nebenleute stehen meist am Rand)
                        mot = min(1.0, seg['motion'] / 0.015)
                        sc += 0.5 * (1.0 - abs(mot - I))
                        if is_drop and 'drop_ok' in seg['tags']:
                            sc += 0.35
                        if I < 0.45 and ('calm' in seg['tags'] or 'closeup' in seg['tags']):
                            sc += 0.25
                        if kind in ('slow', 'velocity') and ('slowmo_ok' in seg['tags']):
                            sc += 0.25
                        if 'shaky' in seg['tags']:
                            sc -= 0.2
                        st_, sb_ = self._safe_rows(mid, s0, s0 + need)
                        if sb_ - st_ < 0.72:
                            sc -= 0.9                                  # viel Schrift im Bild: nur wenn nötig nehmen
                        if mid == prev[1] or mid == nxt_media:
                            sc -= 3.0
                        elif mid == prev[0]:
                            sc -= 0.8
                        sc -= 0.45 * uses.get(mid, 0)
                        for a0, a1 in used_ranges.get(mid, []):
                            ov = max(0.0, min(a1, s0 + need) - max(a0, s0))
                            sc -= 1.2 * ov / max(need, 0.1)
                        sc += rng.uniform(0, 0.15)
                        if sc > best_sc:
                            best_sc, best = sc, (mid, s0, speed, kind, need, seg)
            if best is None:
                raise ValueError('kein Clip ist lang genug für Szene %d (%.2f s)' % (sh['i'] + 1, dur))
            mid, s0, speed, kind, need, seg = best
            sh.update(media=mid, src_in=round(s0, 3), src_len=round(need, 3), speed=speed, speed_kind=kind, seg_tags=seg['tags'],
                      face=[seg['face_cx'], seg['face_cy'], seg['face_h']] if seg['face_ratio'] > 0.3 else None)
            uses[mid] = uses.get(mid, 0) + 1
            used_ranges.setdefault(mid, []).append((s0, s0 + need))
            prev = [prev[1], mid]
        counts = {}
        for sh in plan['shots']:
            counts[self.p['media'][sh['media']]['name']] = counts.get(self.p['media'][sh['media']]['name'], 0) + 1
        self.note('Clips: ' + ', '.join('%s %dx' % (k, v) for k, v in sorted(counts.items(), key=lambda x: -x[1])))

    def _velocity(self, plan, rng, only=None):
        for sh in plan['shots']:
            if only is not None and sh['i'] not in only:
                continue
            st = self._shot_style(plan, sh)
            a = self.an[sh['media']]
            eff = a.get('eff_fps') or 30
            speed, kind = self._speed_plan(plan, sh, st, eff, rng)
            dur = sh['end'] - sh['start']
            need = self._need_src(speed, dur)
            seg = next((s for s in a.get('segments', []) if s['start'] - 0.05 <= sh['src_in'] < s['end']), None)
            room = (seg['end'] - 0.05 - sh['src_in']) if seg else need
            if a['kind'] == 'video' and need > room > 0.05:
                f = room / need
                speed = {'keys': [dict(k, v=k['v'] * f) for k in speed['keys']]} if isinstance(speed, dict) else speed * f
                need = room
            sh.update(speed=speed, speed_kind=kind, src_len=round(need, 3))
            sh['interp'] = 'flow' if (kind != 'normal' and eff < 45) else 'blend'
            if self.opts.get('quality') == 'ki' and kind != 'normal':
                sh['interp'] = 'ai'
        n_v = sum(1 for s in plan['shots'] if s.get('speed_kind') == 'velocity')
        n_s = sum(1 for s in plan['shots'] if s.get('speed_kind') == 'slow')
        self.note('Velocity: %d Szenen mit Tempo-Rampe, %d in Zeitlupe' % (n_v, n_s))

    # ------------------------------------------------------------------ Kamera
    def _accents(self, plan, sh):
        t0 = plan['song_in']
        return [t - t0 for t, w in beat_grid(self.music, t0 + sh['start'] + 0.08, t0 + sh['end'] - 0.08) if w >= 1.0]

    def _window_face(self, mid, a, b, central=0.22):
        """Anteil der Messbilder im Quellbereich [a, b], in denen ein Gesicht nahe der waagerechten Bildmitte ist.
        Ein Abschnitt kann insgesamt viele Gesichter haben, im gewählten Moment aber nur Rücken oder Nebenleute zeigen."""
        smp = (self.an.get(mid) or {}).get('samples') or {}
        t, cx = smp.get('t') or [], smp.get('face_cx') or []
        if not t or len(cx) != len(t):
            return None
        sel = [i for i, x in enumerate(t) if a - 0.09 <= x <= b + 0.09]
        if not sel:
            return None
        return float(np.mean([1.0 if (cx[i] is not None and abs(cx[i] - 0.5) < central) else 0.0 for i in sel]))

    def _face_track(self, sh):
        from ..analysis.video import face_track
        med = self.p['media'][sh['media']]
        if med['kind'] != 'video':
            return None
        key = (sh['media'], sh['src_in'], sh['src_len'])
        if key not in self.face_cache:
            try:
                self.face_cache[key] = face_track(med['path'], max(0.0, sh['src_in'] - 0.1), sh['src_len'] + 0.2, crop=med.get('crop'))
            except Exception:
                self.face_cache[key] = None
        return self.face_cache[key]

    def _motion(self, plan, rng, only=None):
        W, H = self.p['settings']['width'], self.p['settings']['height']
        face_target = self.opts.get('face_size') or (0.24 if H > W else 0.3)
        for sh in plan['shots']:
            if only is not None and sh['i'] not in only:
                continue
            st = self._shot_style(plan, sh)
            med = self.p['media'][sh['media']]
            crop = med.get('crop')
            sw, sh_ = (crop[2], crop[3]) if crop else (med['width'], med['height'])
            dur = sh['end'] - sh['start']
            sec = self.section_at(plan, sh['start'])
            I = sec['intensity']
            s0 = max(W / sw, H / sh_)
            vis_w1, vis_h1 = (W / s0) / sw, (H / s0) / sh_          # sichtbarer Anteil der Quelle bei Zoom 1
            ft = self._face_track(sh) if sh.get('face') else None
            fh = None
            if ft and ft.get('h'):
                fh = float(np.median(ft['h']))
            elif sh.get('face'):
                fh = sh['face'][2]
            z0 = 1.0
            if fh and fh > 0.02:
                z0 = float(np.clip(face_target / (fh / vis_h1), 1.0, 1.3))
            if ft and ft.get('cx'):
                fx0, fx1 = float(np.min(ft['cx'])), float(np.max(ft['cx']))
            elif sh.get('face'):
                fx0 = fx1 = sh['face'][0]
            else:
                fx0 = fx1 = 0.5
            s_top, s_bot = self._safe_rows(sh['media'], sh['src_in'], sh['src_in'] + sh.get('src_len', dur),
                                           fx0 - vis_w1 / 2 - 0.02, fx1 + vis_w1 / 2 + 0.02)
            need_z = max(1.0, vis_h1 / max(s_bot - s_top, 1e-3) * 1.01)       # Einblendungen bleiben außerhalb
            if self.opts.get('transfer'):                                  # Bewegung kommt aus der Vorlage: ruhiger Ausschnitt
                st = dict(st, zoom=0.0, punch=0.0, shake=0.0)
            total = 1.0 + (0.04 + 0.2 * st['zoom']) * min(1.6, max(0.5, dur / 1.2)) if not self.opts.get('transfer') else 1.0
            zoom_out = rng.random() < 0.25 * (1 - st['energy'])
            z_end = min(z0 * total, 1.45)
            if zoom_out:
                z0, z_end = z_end, z0
            curve = 'easeIn' if st['energy'] > 0.6 and not zoom_out else ('easeInOut' if st['smooth'] > 0.5 else 'linear')
            keys = []
            is_drop = any(abs(sh['start'] - d) < 0.05 for d in plan.get('drops', []))
            punch = st['punch'] * (0.4 + I) * (1.6 if is_drop else 1.0)
            if punch > 0.12 and (is_drop or rng.random() < st['punch']):
                zp = min(z0 * (1 + 0.28 * punch), 1.5)
                tp = min(0.28, dur * 0.35)
                keys.append({'t': 0.0, 'v': round(zp, 4), 'i': 'expoOut'})
                z_mid = z0 + (z_end - z0) * (tp / dur)
                keys.append({'t': round(tp, 4), 'v': round(z_mid, 4), 'i': curve})
            else:
                keys.append({'t': 0.0, 'v': round(z0, 4), 'i': curve})
            keys.append({'t': round(dur, 4), 'v': round(z_end, 4), 'i': 'linear'})
            zmin_keys = min(k['v'] for k in keys)
            if zmin_keys < need_z:
                f = need_z / zmin_keys
                for k in keys:
                    k['v'] = round(min(1.8, k['v'] * f), 4)
            sh['scale'] = {'keys': keys}
            # Gesicht mittig (geglättete Spur), innerhalb des sicheren Bereichs
            ty = self.opts.get('face_y', 0.4 if H > W else 0.42)
            dy = ty - 0.5
            ax_keys, ay_keys = [], []
            has_face = bool((ft and ft.get('cx')) or sh.get('face'))
            n = max(2, int(dur * 6) + 1)
            for j in range(n):
                t = dur * j / (n - 1)
                z = anim.value(sh['scale'], t)
                vw, vh = vis_w1 / z, vis_h1 / z
                if ft and ft.get('cx'):
                    tmp = model.new_clip('x', 0, dur, 0)
                    tmp['time']['speed'] = sh['speed']
                    srel = timemap.src_time(tmp, t) + 0.1
                    cx = float(np.interp(srel, ft['t'], ft['cx']))
                    cy = float(np.interp(srel, ft['t'], ft['cy']))
                    cyh = cy + (0.12 * (fh or 0.2))                          # etwas unter die Augen: Gesicht + Hals
                elif sh.get('face'):
                    cx, cyh = sh['face'][0], sh['face'][1] + 0.1 * sh['face'][2]
                else:
                    cx, cyh = 0.5, 0.5
                dyc = dy if has_face else 0.0
                ax = float(np.clip(cx, vw / 2, 1 - vw / 2))
                lo, hi = max((0.5 + dyc) * vh, s_top + (0.5 + dyc) * vh), min(1 - (0.5 - dyc) * vh, s_bot - (0.5 - dyc) * vh)
                ay = float(np.clip(cyh, min(lo, hi), max(lo, hi)))
                ax_keys.append({'t': round(t, 4), 'v': round(ax, 4), 'i': 'linear'})
                ay_keys.append({'t': round(t, 4), 'v': round(ay, 4), 'i': 'linear'})
            sh['anchor'] = [{'keys': ax_keys}, {'keys': ay_keys}]
            sh['y'] = round(dy, 4) if has_face else 0.0
            # Shakes auf Akzenten
            sh['shake'] = None
            if st['shake'] > 0.04:
                acc = self._accents(plan, sh)
                if is_drop:
                    acc = [sh['start']] + acc
                amp = 6 + 46 * st['shake']
                ks = []
                for ta in acc:
                    if rng.random() > st['shake_density'] * (0.5 + I) and not (is_drop and ta == sh['start']):
                        continue
                    tl = ta - sh['start']
                    if ks and tl - ks[-1]['t'] < 0.15:
                        continue
                    if tl > 0.02:
                        ks.append({'t': round(max(0.0, tl - 0.02), 4), 'v': 0.0, 'i': 'linear'})
                    ks.append({'t': round(tl, 4), 'v': round(amp * (1.3 if is_drop else 1.0), 2), 'i': 'expoOut'})
                    ks.append({'t': round(min(dur, tl + 0.3), 4), 'v': 0.0, 'i': 'linear'})
                if ks:
                    sh['shake'] = {'keys': ks, 'zoom': round(1.03 + 0.06 * st['shake'], 3)}
            sh['rot_drift'] = round(rng.uniform(-1.2, 1.2) * (1 if st['energy'] < 0.6 else 0.4), 3) if st['smooth'] > 0.5 else 0.0
            sh['motion_blur'] = {'on': st['motion_blur'] > 0.1, 'shutter': round(90 + 270 * st['motion_blur'], 1), 'samples': 12, 'content': True}
        n_sh = sum(1 for s in plan['shots'] if s.get('shake'))
        self.note('Kamera: Gesicht mittig, Dauer-Zoom je Szene, %d Szenen mit Shakes auf Akzenten' % n_sh)

    # ------------------------------------------------------------------ Übergänge
    def _transitions(self, plan, rng, only=None):
        if self.opts.get('transfer'):
            fps = float(self.fps)
            diss = self.opts.get('ref_dissolves') or {}
            for sh in plan['shots']:
                sh['transition'] = None                                # Übergänge entstehen aus der Vorlage (Bild für Bild)
                k = str(int(round(sh['start'] * fps)))
                if sh['i'] > 0 and k in diss:                           # Überblendung der Vorlage an diesem Schnitt
                    sh['transition'] = {'type': 'dissolve', 'dur': round(max(2, diss[k] + 1) / fps, 4), 'align': 0.5, 'params': {}}
            return
        bd = 60.0 / plan['bpm']
        shots = plan['shots']
        made = {}
        last_combo = None
        for k in range(1, len(shots)):
            sh, pr = shots[k], shots[k - 1]
            if only is not None and sh['i'] not in only:     # Übergang gehört zum Clip danach: beibehaltene Clips behalten ihn
                continue
            sh.pop('combo', None)
            st = self._shot_style(plan, sh)
            I = self.section_at(plan, sh['start'])['intensity']
            is_drop = any(abs(sh['start'] - d) < 0.05 for d in plan.get('drops', []))
            tr = None
            if is_drop and st['flash'] + st['punch'] > 0.2:
                tr = rng.choices(['flash', 'zoom_in', 'whip'], [0.5 + st['flash'], 0.5 + st['punch'], 0.4])[0]
            elif rng.random() < st['trans_density'] * (0.55 + 0.6 * I):
                types = list(st['transitions'].keys())
                w = [st['transitions'][t] for t in types]
                if types:
                    tr = rng.choices(types, w)[0]
            if tr == 'morph':
                # Morph verformt Bild A in Bild B: sauber nur bei derselben Aufnahme kurz hintereinander (Sprung-Schnitt);
                # zwischen verschiedenen Clips „schmilzt“ das Gesicht -> Überblendung
                fa, fb = pr.get('face'), sh.get('face')
                same = pr.get('media') == sh.get('media') and abs(pr.get('src_in', 0) + pr.get('src_len', 0) - sh.get('src_in', 0)) < 1.5
                if not (same and fa and fb and abs(fa[0] - fb[0]) < 0.12 and abs(fa[2] - fb[2]) < 0.1):
                    tr = 'dissolve'
            if tr is None:
                sh['transition'] = None
                continue
            short = min(sh['end'] - sh['start'], pr['end'] - pr['start'])
            if tr in ('whip', 'zoom_in', 'zoom_out', 'spin', 'stretch', 'shake'):
                dur = bd * (0.35 + 0.4 * st['smooth'])
            elif tr in ('dissolve', 'blur', 'morph', 'luma', 'circle', 'shape', 'cube'):
                dur = bd * (0.5 + 0.6 * st['smooth'])
            elif tr == 'flash':
                dur = 0.22
            else:
                dur = 0.18
            dur = float(np.clip(dur, 0.12, 0.85 * short))
            params = {}
            if tr == 'whip':
                params['direction'] = 'left' if (k % 2 == 0) else 'right'
            if tr == 'cube':                            # Würfel: abwechselnd zur Seite, am Drop nach oben
                params['direction'] = 'up' if is_drop else ('left' if (k % 2 == 0) else 'right')
            if tr == 'zoom_in':
                params = {'amount': round(0.4 + 0.5 * st['punch'], 3), 'blur': round(0.25 + 0.4 * st['motion_blur'], 3)}
            if tr == 'flash':
                params = {'strength': round(0.6 + 0.4 * st['flash'], 3)}
            cb = self._combo_for(tr, st, I, is_drop, k, last_combo, rng)
            if cb is not None:                   # Kombi-Übergang: Keyframes auf beiden Clips (bearbeitbar), harter Schnitt
                fr = combo_mod.RECIPES[cb]['frames']
                f = 0.8 + 0.6 * st['smooth']
                fmax = max(2, int(0.45 * short * self.fps))
                sh['combo'] = {'recipe': cb, 'strength': round(float(np.clip((0.6 + 0.6 * st['punch']) * (0.75 + 0.5 * I), 0.4, 1.5)), 3),
                               'frames': [int(np.clip(round(fr[0] * f), 2, fmax)), int(np.clip(round(fr[1] * f), 2, fmax))],
                               'direction': 1 if k % 2 == 0 else -1}
                sh['transition'] = None
                last_combo = cb
                made[combo_mod.RECIPES[cb]['label']] = made.get(combo_mod.RECIPES[cb]['label'], 0) + 1
                continue
            sh['transition'] = {'type': tr, 'dur': round(dur, 3), 'align': 0.5, 'params': params}
            made[tr] = made.get(tr, 0) + 1
        self.note('Übergänge: ' + (', '.join('%s %dx' % kv for kv in sorted(made.items(), key=lambda x: -x[1])) or 'nur harte Schnitte'))

    COMBO_FOR = {'whip': ['whip_blur'], 'zoom_in': ['zoom_through', 'zoom_blur_spin'], 'spin': ['zoom_blur_spin', 'spin_flash'],
                 'flash': ['flash_zoom_shake', 'spin_flash'], 'shake': ['flash_zoom_shake'], 'glitch': ['rgb_punch'],
                 'blur': ['blur_to_sharp']}

    def _combo_for(self, tr, st, I, is_drop, k, last, rng):
        """Übergangsart -> Kombi-Übergang (mehrere Bewegungen zugleich, mit Bewegungsunschärfe). Am Drop der stärkste,
        nie zweimal derselbe hintereinander; ruhige Stile behalten weiche Übergänge (Überblenden, Morph)."""
        if self.opts.get('no_combo'):
            return None
        opts = list(self.COMBO_FOR.get(tr, []))
        if not opts:
            return None
        if is_drop:
            opts = ['flash_zoom_shake', 'velocity_punch'] if st['punch'] + st['flash'] > 0.6 else ['velocity_punch', 'zoom_blur_spin']
        elif tr == 'zoom_in' and st['punch'] > 0.55:
            opts = ['zoom_blur_spin', 'velocity_punch', 'zoom_through']
        elif tr == 'zoom_in' and st['smooth'] > 0.6:
            opts = ['zoom_through']
        alt = [o for o in opts if o != last]
        if not alt:                                   # gleiche Art wie eben: verwandtes Rezept nehmen
            alt = [o for o in ('zoom_through', 'whip_blur', 'blur_to_sharp', 'zoom_blur_spin') if o != last]
        return rng.choice(alt)

    # ------------------------------------------------------------------ Effekte & Farbe
    def _effects(self, plan, rng):
        if self.opts.get('transfer'):
            plan['fx'] = []
            self.note('Effekte, Übergänge und Farbe: Bild für Bild aus der Vorlage übertragen')
            return
        st = plan['style']
        D = plan['duration']
        fx = []
        budget = st['budget']
        flash_keys = []
        if st['flash'] > 0.15:
            times = list(plan.get('drops', []))
            if st['flash'] > 0.45:
                t0 = plan['song_in']
                strong = [t - t0 for t, w in beat_grid(self.music, t0, t0 + D) if w >= 1.4]
                times += [t for t in strong if all(abs(t - x) > 1.0 for x in times)][:int(3 * st['flash'])]
            for t in sorted(times):
                if t <= 0.05:
                    continue
                flash_keys += [{'t': round(t - 0.02, 4), 'v': 0.0, 'i': 'linear'}, {'t': round(t, 4), 'v': round(0.55 + 0.35 * st['flash'], 3), 'i': 'expoOut'},
                               {'t': round(min(D, t + 0.22), 4), 'v': 0.0, 'i': 'linear'}]
        if flash_keys and len(fx) < budget:
            e = fxb.new_effect('flash', amount={'keys': flash_keys})
            fx.append(e)
        if st['rgb'] > 0.3 and len(fx) < budget:
            t0 = plan['song_in']
            acc = [t - t0 for t, w in beat_grid(self.music, t0, t0 + D) if w >= 1.0]
            ks = []
            for t in acc[::2]:
                ks += [{'t': round(max(0, t - 0.01), 4), 'v': 0.0, 'i': 'linear'}, {'t': round(t, 4), 'v': round(10 + 20 * st['rgb'], 1), 'i': 'expoOut'},
                       {'t': round(min(D, t + 0.18), 4), 'v': 0.0, 'i': 'linear'}]
            if ks:
                fx.append(fxb.new_effect('rgb_split', distance={'keys': ks}))
        if st['light_leak'] > 0.3 and len(fx) < budget:
            fx.append(fxb.new_effect('light_leak', intensity=round(0.25 + 0.4 * st['light_leak'], 3)))
        plan['fx'] = fx
        self.note('Akzent-Effekte: ' + (', '.join(e['type'] for e in fx) or 'keine') + ' (Budget %d)' % budget)

    def _color(self, plan, variant=0):
        stats = []
        for sh in plan['shots']:
            stats.append(coloring.shot_stats(self.an[sh['media']], sh['src_in'], sh['src_in'] + sh.get('src_len', 1.0)))
        params = coloring.match_params(stats, plan['style'], strength=0.9 if plan['style'].get('quality_boost') else 0.8)
        for sh, prm in zip(plan['shots'], params):
            sh['match'] = prm
        look, grade = coloring.build_grade(plan['style'], variant)
        if self.opts.get('transfer'):
            look, grade = 'aus der Vorlage', []                       # Farbe/Filter je Bild aus der Vorlage
        plan['look'] = look
        plan['grade'] = grade
        self.note('Coloring: Szenen angeglichen (Helligkeit, Kontrast, Farbstich, Haut geschützt), Look „%s“' % look)

    # ------------------------------------------------------------------ Planen
    def plan(self, prev=None, stages=ALL_STAGES, only=None, seed=None, color_variant=0):
        plan = copy.deepcopy(prev) if prev else {}
        plan['style'] = plan.get('style') or self.opts['style']
        plan.setdefault('shot_style', {})
        seed = plan.get('seed', 1) if seed is None else seed
        plan['seed'] = seed
        rng = random.Random(seed)
        if 'segment' in stages or 'song_in' not in plan:
            self._segment(plan)
        else:
            self._intensities(plan)
        if 'cuts' in stages or 'shots' not in plan:
            self._cuts(plan, rng)
            only = None
            stages = ALL_STAGES
        if 'clips' in stages:
            self._clips(plan, random.Random(seed + 11), only)
        if 'velocity' in stages:
            self._velocity(plan, random.Random(seed + 13), only)
        if 'motion' in stages:
            self._motion(plan, random.Random(seed + 17), only)
        if 'transitions' in stages:
            self._transitions(plan, random.Random(seed + 19), only)
        if 'effects' in stages or 'fx' not in plan:
            self._effects(plan, random.Random(seed + 23))
        if 'color' in stages or 'grade' not in plan:
            self._color(plan, color_variant)
        return plan

    # ------------------------------------------------------------------ Timeline bauen
    def clip_for_shot(self, plan, sh):
        c = model.new_clip(sh['media'], sh['start'], round(sh['end'] - sh['start'], 4), sh['src_in'], name='Szene %d' % (sh['i'] + 1))
        c['time'] = {'speed': sh['speed'], 'reverse': False, 'interp': sh.get('interp', 'blend')}
        c['fit'] = 'cover'
        c['transform'] = {'scale': sh['scale'], 'anchor_x': sh['anchor'][0], 'anchor_y': sh['anchor'][1], 'y': sh.get('y', 0.0)}
        if sh.get('rot_drift'):
            d = sh['end'] - sh['start']
            c['transform']['rotation'] = {'keys': [{'t': 0.0, 'v': 0.0, 'i': 'easeInOut'}, {'t': round(d, 4), 'v': sh['rot_drift']}]}
            sc = c['transform']['scale']
            for k in sc['keys']:
                k['v'] = round(min(1.55, k['v'] * (1 + abs(sh['rot_drift']) * 0.012)), 4)
        c['motion_blur'] = dict(sh.get('motion_blur') or {'on': False})
        c['audio']['mute'] = True
        c['effects'] = []
        if sh.get('match'):
            c['effects'].append(fxb.new_effect('color_match', **sh['match']))
        if sh.get('shake'):
            c['effects'].append(fxb.new_effect('shake', amplitude={'keys': sh['shake']['keys']}, zoom=sh['shake']['zoom'], frequency=10.0,
                                               rotation=1.2, style='smooth', seed=sh['i'] + 1))
        c['transition_in'] = copy.deepcopy(sh.get('transition'))
        c['ai_shot'] = sh['i']
        self._ensure_cover(c)
        return c

    def _ensure_cover(self, c):
        """Ränder vermeiden: über die ganze Szene (inkl. Verschlusszeit, Shake, Drehung) prüfen und nur so viel nachzoomen wie nötig"""
        from ..compositor import Renderer
        med = self.p['media'][c['media']]
        crop = med.get('crop')
        sw, sh_ = (crop[2], crop[3]) if crop else (med['width'], med['height'])
        r = Renderer(self.p, scale=0.25)
        shutter = (c['motion_blur'].get('shutter', 180.0) / 360.0 / self.fps) if c['motion_blur'].get('on') else 0.0
        n = max(4, int(c['dur'] * 20))
        need = 1.0
        for j in range(n + 1):
            t = c['dur'] * j / n
            for off in ((-shutter / 2, 0.0, shutter / 2) if shutter else (0.0,)):
                need = max(need, r.cover_factor(c, t + off, sw, sh_, med))
        if need > 1.0005:
            f = min(need * 1.004, 1.25)
            sc = c['transform']['scale']
            for k in sc['keys']:
                k['v'] = round(min(1.6, k['v'] * f), 4)
            self.cover_fixes = getattr(self, 'cover_fixes', 0) + 1
        return need

    def build(self, plan, keep_clips=None, text=None):
        """Timeline aus dem Plan bauen. keep_clips: {Szenen-Nr: vorhandenes Clip-dict}, das unverändert bleibt"""
        p = self.p
        D = plan['duration']
        tracks = {t.get('ai_role'): t for t in p['tracks'] if t.get('ai_role')}
        if 'video' not in tracks:
            vt = next((t for t in p['tracks'] if t['kind'] == 'video' and not t['clips']), None) or model.new_track('video', 'KI-Video')
            if vt not in p['tracks']:
                p['tracks'].insert(0, vt)
            vt['ai_role'] = 'video'
            vt['name'] = 'KI-Video'
            tracks['video'] = vt
        if 'music' not in tracks:
            at = next((t for t in p['tracks'] if t['kind'] == 'audio' and not t['clips']), None) or model.new_track('audio', 'Musik')
            if at not in p['tracks']:
                p['tracks'].append(at)
            at['ai_role'] = 'music'
            tracks['music'] = at
        vt = tracks['video']
        new = []
        for sh in plan['shots']:
            if keep_clips and sh['i'] in keep_clips:
                c = copy.deepcopy(keep_clips[sh['i']])
                c['start'], c['dur'] = sh['start'], round(sh['end'] - sh['start'], 4)
            else:
                c = self.clip_for_shot(plan, sh)
            sh['clip_id'] = c['id']
            new.append(c)
        vt['clips'] = new
        for k in range(1, len(plan['shots'])):            # Kombi-Übergänge zwischen den fertigen Clips schreiben
            sh = plan['shots'][k]
            a, b = new[k - 1], new[k]
            cb = sh.get('combo')
            want = [cb['recipe'], round(float(cb['strength']), 4), int(cb['frames'][0]), int(cb['frames'][1]),
                    -1 if cb.get('direction', 1) == -1 else 1] if cb else None
            sides = []                                 # beibehaltene Clips mit gleichem Übergang bleiben unberührt
            for side, c, i in (('out', a, plan['shots'][k - 1]['i']), ('in', b, sh['i'])):
                if not (keep_clips and i in keep_clips and combo_mod.spec_of(c, side) == want):
                    sides.append(side)
            if not sides:
                continue
            if cb:
                try:
                    combo_mod.apply(p, a, b, cb['recipe'], cb['strength'], tuple(cb['frames']), cb.get('direction', 1), self.fps,
                                    sides=tuple(sides))
                except ValueError as e:
                    self.note('Kombi-Übergang %d übersprungen: %s' % (k, e))
            else:
                combo_mod.remove(a if 'out' in sides else None, b if 'in' in sides else None)
        at = tracks['music']
        song = model.new_clip(self.opts['song'], 0.0, D, plan['song_in'], name='Song')
        song['audio']['fade_out'] = 0.35 if plan['song_in'] + D < self.music['duration'] - 0.5 else 0.0
        at['clips'] = [_keep_if_same(at['clips'][0] if at['clips'] else None, song)]
        if plan.get('fx'):
            if 'fx' not in tracks:
                ft = model.new_track('adjust', 'KI-Effekte')
                ft['ai_role'] = 'fx'
                idx = p['tracks'].index(vt) + 1
                p['tracks'].insert(idx, ft)
                tracks['fx'] = ft
            ac = model.new_clip(None, 0.0, D, kind='adjust', name='Akzente')
            ac['effects'] = copy.deepcopy(plan['fx'])
            old = tracks['fx']['clips'][0] if tracks['fx']['clips'] else None
            tracks['fx']['clips'] = [_keep_if_same(old, ac)]
        elif 'fx' in tracks:
            tracks['fx']['clips'] = []
        if text:
            if 'text' not in tracks:
                tt = model.new_track('text', 'Text')
                tt['ai_role'] = 'text'
                p['tracks'].append(tt)
                tracks['text'] = tt
            tc = model.new_clip(None, 0.0, D, kind='text', name='Text')
            tc['text'].update({'text': text, 'font': 'TikTokSans', 'size': 64, 'stroke': 5.0, 'color': [1, 1, 1], 'stroke_color': [0, 0, 0]})
            tc['transform']['y'] = -0.3
            tracks['text']['clips'] = [tc]
        if _strip_ids(p.get('grade')) != _strip_ids(plan['grade']):
            p['grade'] = copy.deepcopy(plan['grade'])
        p['settings']['duration'] = D
        t0 = plan['song_in']
        downs = set(round(d, 3) for d in self.music['downbeats'])
        p['markers'] = [{'t': round(b - t0, 4), 'kind': 'downbeat' if round(b, 3) in downs else 'beat', 'label': '', 'strength': 1.0}
                        for b in self.music['beats'] if t0 <= b < t0 + D]
        p['markers'] += [{'t': d, 'kind': 'drop', 'label': 'Drop', 'strength': 2.0} for d in plan.get('drops', [])]
        p['markers'].sort(key=lambda m: m['t'])
        return p


def _strip_ids(o):
    if isinstance(o, dict):
        return {k: _strip_ids(v) for k, v in o.items() if k != 'id'}
    if isinstance(o, list):
        return [_strip_ids(v) for v in o]
    return o


def _keep_if_same(old, new):
    """vorhandenen Clip behalten, wenn er inhaltlich gleich ist (stabile IDs, ehrlicher Versionsvergleich)"""
    if old is not None and _strip_ids(old) == _strip_ids(new):
        return old
    return new


def apply_changes(plan, changes, scope_shots, ref_style=None):
    """Änderungswünsche auf Stil bzw. Szenen-Stile anwenden. Gibt (Stufen, neue Saat, Look-Variante) zurück."""
    stages = set()
    reseed = False
    color_variant = 0
    style_keys = {
        'zoom': ['zoom', 'punch'], 'punch': ['punch'], 'shake': ['shake', 'shake_density'], 'motion_blur': ['motion_blur'],
        'velocity': ['velocity'], 'slowmo': ['slowmo'], 'flash': ['flash'], 'glow': ['glow'], 'grain': ['grain'], 'rgb': ['rgb'],
        'vignette': ['vignette'], 'sharpen': ['sharpen'], 'contrast': ['contrast'], 'darkness': ['darkness'], 'warmth': ['warmth'],
        'saturation': ['saturation'], 'bw': ['bw'],
    }
    stage_of = {'zoom': 'motion', 'punch': 'motion', 'shake': 'motion', 'motion_blur': 'motion', 'velocity': 'velocity', 'slowmo': 'velocity',
                'flash': 'effects', 'glow': 'color', 'grain': 'color', 'rgb': 'effects', 'vignette': 'color', 'sharpen': 'color', 'contrast': 'color',
                'darkness': 'color', 'warmth': 'color', 'saturation': 'color', 'bw': 'color'}
    targets = []
    if scope_shots is None:
        targets.append(plan['style'])
    else:
        for i in scope_shots:
            st = plan['shot_style'].setdefault(str(i), {})
            targets.append(st)

    def get(target, k):
        return target.get(k, plan['style'][k])

    def setv(k, fn):
        for tg in targets:
            tg[k] = fn(get(tg, k))
            if isinstance(tg[k], float):
                tg[k] = float(np.clip(tg[k], -1.0 if k in ('warmth', 'saturation') else 0.0, 16.0 if k == 'shot_beats' else 1.0))
    for ch in changes:
        a, d, mode, val = ch['aspect'], ch.get('delta') or 0.0, ch.get('mode', 'scale'), ch.get('value')
        if a in style_keys:
            for k in style_keys[a]:
                if mode == 'set':
                    setv(k, lambda v, val=val: float(val))
                elif mode == 'add':
                    setv(k, lambda v, d=d: v + d)
                else:
                    setv(k, lambda v, d=d: max(v, 0.08) * (1 + d) if d > 0 else v * (1 + d))
            stages.add(stage_of[a])
            if a in ('velocity', 'slowmo'):
                stages.update(['motion', 'transitions'])
        elif a.endswith('_other'):
            if a == 'color_other':
                color_variant = plan.get('color_variant', 0) + 1
                plan['color_variant'] = color_variant
                stages.add('color')
            elif a in ('clips_other', 'shot_other'):
                stages.update(['clips', 'velocity', 'motion', 'transitions', 'color'])
                reseed = True
            elif a == 'motion_other':
                stages.add('motion')
                reseed = True
            elif a == 'transitions_other':
                stages.add('transitions')
                reseed = True
            else:
                stages.add(stage_of.get(a[:-6], 'motion'))
                reseed = True
        elif a == 'intensity':
            for k in ('energy', 'zoom', 'punch', 'shake', 'velocity', 'trans_density', 'flash'):
                setv(k, lambda v, d=d: v + d * 0.6)
            setv('shot_beats', lambda v, d=d: v * (1 - 0.5 * d))
            setv('smooth', lambda v, d=d: v - d * 0.3)
            stages.update(['cuts', 'clips', 'velocity', 'motion', 'transitions', 'effects'])
        elif a == 'transitions_smooth':
            setv('smooth', lambda v: v + 0.3)
            setv('motion_blur', lambda v: v + 0.2)
            for tg in targets:
                tw = dict(get(tg, 'transitions'))
                for k in ('glitch', 'shake', 'rgb', 'flash', 'spin', 'pixelate', 'tile'):
                    tw.pop(k, None)
                for k in ('zoom_in', 'dissolve', 'blur', 'morph', 'whip'):
                    tw[k] = tw.get(k, 0.05) + 0.12
                tot = sum(tw.values())
                tg['transitions'] = {k: v / tot for k, v in tw.items()}
            stages.update(['transitions', 'motion'])
        elif a == 'transitions':
            setv('trans_density', lambda v, d=d: v * (1 + d) if d < 0 else v + d * 0.5)
            stages.add('transitions')
        elif a == 'cube_transitions':                   # 3D-Würfel-Übergänge mehr/weniger
            for tg in targets:
                tw = dict(get(tg, 'transitions'))
                tot = sum(tw.values()) or 1.0
                tw['cube'] = max(0.0, tw.get('cube', 0.0) + d * 0.5 * tot)
                if tw['cube'] <= 1e-6:
                    tw.pop('cube')
                tot = sum(tw.values()) or 1.0
                tg['transitions'] = {k: v / tot for k, v in tw.items()}
            if d > 0:
                setv('trans_density', lambda v: max(v, 0.5))
            stages.add('transitions')
        elif a == 'cuts':
            setv('shot_beats', lambda v, d=d: v * (1 + d))
            stages.update(['cuts'])
        elif a == 'speed':
            setv('speed_factor', lambda v, d=d: (v if v else 1.0) * (1 + d))
            if d > 0:
                setv('slowmo', lambda v: v * 0.5)
            stages.update(['velocity', 'motion', 'transitions'])
        elif a == 'drop':
            for s in plan['sections']:
                if s['label'] == 'drop' or (plan.get('drops') and s['start'] >= plan['drops'][0] - 0.01):
                    s['boost'] = s.get('boost', 0.0) + 0.25
            for k in ('punch', 'flash', 'shake'):
                setv(k, lambda v: v + 0.2)
            stages.update(['motion', 'transitions', 'effects'])
        elif a == 'overload':
            setv('budget', lambda v: max(1, v - 2))
            for k in ('shake', 'flash', 'rgb', 'trans_density', 'light_leak', 'grain'):
                setv(k, lambda v: v * 0.55)
            stages.update(['motion', 'transitions', 'effects', 'color'])
        elif a == 'quality':
            plan['style']['quality_boost'] = True
            for k, v in (('sharpen', 0.5), ('rgb', 0.0), ('grain', 0.05)):
                setv(k, lambda x, v=v: v)
            setv('motion_blur', lambda v: max(v, 0.7))
            plan['style']['look'] = plan['style'].get('look') or 'Clean (wie geleckt)'
            stages.update(['color', 'motion', 'effects', 'velocity'])
        elif a == 'reference' and ref_style:
            for k, v in ref_style.items():
                if k == 'transition_weights':
                    tw = {t: w for t, w in v.items() if t != 'cut'}
                    if tw:
                        plan['style']['transitions'] = tw
                    plan['style']['trans_density'] = float(np.clip(1 - v.get('cut', 0.5), 0.1, 0.9))
                elif k in plan['style']:
                    plan['style'][k] = v
            stages.update(ALL_STAGES[1:])
    if scope_shots is None:
        plan['style'] = styles_mod.clamp(plan['style'])
    return stages, reseed, color_variant
