"""KI-Editing-Agent: verbindet Analyse, Sprachverständnis, Regisseur, Rendern, Qualitätsprüfung und Versionen.

    agent = EditAgent(session)
    res = agent.create('Mach ein smoothes Hyunjin Edit mit starkem Drop', song=media_id)   # Version 1
    res = agent.instruct('Weniger Shakes, Übergänge flüssiger')                            # Version 2 (Rest bleibt)

Ablauf jeder Bearbeitung: verstehen -> planen -> Timeline bauen -> Vorschau rendern -> messen -> verbessern (bis 2 Runden)
-> Version speichern (mit Notizen, was die KI entschieden und geprüft hat)."""
import copy
import json
import os
import time

from .. import model
from ..analysis import cached
from ..analysis.audio import analyze_music
from ..analysis.video import analyze_clip
from ..analysis.reference import analyze_reference
from ..render import export, export_settings
from . import language, styles as styles_mod, qa as qa_mod
from .director import Director, apply_changes, ALL_STAGES


class AgentError(Exception):
    pass


# bei übertragener Vorlage gewollt: Schwarzbilder, Blitze, Farbsprünge, Schnitte der Vorlage, Shakes
INTENTIONAL = {'black_frames', 'color_jump', 'flicker', 'frozen', 'off_beat', 'overload', 'crushed_blacks', 'black_edges',
               'oversharp', 'shake_strong'}


class EditAgent:
    def __init__(self, session, log=None, preview_width=360):
        self.s = session
        self.cache = os.path.join(session.lib.root, '.analysis')
        self.say = log or (lambda m: None)
        self.preview_width = preview_width
        self._analyses = {}

    # ------------------------------------------------------------------ Analyse
    def media_analyses(self, ids=None):
        out = {}
        for mid, m in self.s.p['media'].items():
            if ids is not None and mid not in ids:
                continue
            if m['kind'] not in ('video', 'image') or m.get('role') in ('song', 'reference'):
                continue
            t0 = time.time()
            if m['kind'] == 'video' and m.get('crop_user') and m.get('crop'):
                a = cached('clip', m['path'], analyze_clip, self.cache, crop=tuple(m['crop']))   # eigener Bildbereich
            else:
                a = cached('clip', m['path'], analyze_clip, self.cache)
                if m['kind'] == 'video' and m.get('crop') != a.get('crop'):
                    m['crop'] = a.get('crop')                         # Bildbereich ohne Leisten (Lagen beziehen sich darauf)
            out[mid] = a
            self.say('Clip analysiert: %s (%.1f s)' % (m['name'], time.time() - t0))
        self._analyses = out
        return out

    def music_analysis(self, song):
        m = self.s.p['media'][song]
        return cached('music', m['path'], analyze_music, self.cache)

    def _pick_song(self, song):
        if song:
            if song not in self.s.p['media']:
                raise AgentError('Song %s ist nicht importiert' % song)
            return song
        cands = [k for k, v in self.s.p['media'].items() if v['kind'] == 'audio']
        cands += [k for k, v in self.s.p['media'].items() if v.get('role') == 'song']
        if not cands:
            raise AgentError('Kein Song im Projekt. Bitte einen Song importieren.')
        return cands[0]

    def known_persons(self):
        ps = set()
        for m in self.s.p['media'].values():
            ps.update(m.get('tags', {}).get('person', []))
        return sorted(ps)

    # ------------------------------------------------------------------ Rendern & Prüfen
    def render(self, out_path, final=False, fps=None, resolution=None):
        p = self.s.p
        if final:
            es = export_settings(p, resolution=resolution, fps=fps, workers=4)
        else:
            es = export_settings(p, resolution=self.preview_width / float(min(p['settings']['width'], p['settings']['height'])),
                                 fps=fps, workers=4, preset='veryfast')
        return export(p, out_path, es, project_dir=self.s.dir)

    def _check(self, plan, label):
        path = os.path.join(self.s.dir, 'renders', 'pruefung_%s.mp4' % label)
        t0 = time.time()
        rep = self.render(path)
        self.say('Prüf-Vorschau gerendert (%.0f s)' % (time.time() - t0))
        intent = INTENTIONAL if self.s.p.get('transfer') else None
        q = qa_mod.check(self.s.p, path, plan, plan['style'], rep, analyses=self._analyses, intentional=intent,
                         project_dir=self.s.dir)
        self.say(qa_mod.summary_de(q))
        return path, rep, q

    def _fixes(self, plan, q):
        """Befunde der Prüfung in Plan-Änderungen übersetzen; gibt (Stufen, betroffene Szenen, Notizen) zurück"""
        stages, shots, notes = set(), set(), []
        st = plan['style']
        for f in q['findings']:
            fx = f.get('fix')
            idx = [s - 1 for s in f.get('shots') or [] if s]
            if fx in ('borders', 'zoom'):
                for i in idx or range(len(plan['shots'])):
                    ss = plan['shot_style'].setdefault(str(i), {})
                    ss['zoom'] = min(1.0, ss.get('zoom', st['zoom']) + 0.15)
                    shots.add(i)
                stages.add('motion')
                notes.append('Ränder: Zoom in %d Szenen erhöht' % len(idx or plan['shots']))
            elif fx == 'shake':
                st['shake'] *= 0.6
                stages.add('motion')
                notes.append('Shakes um 40 % reduziert')
            elif fx == 'interp':
                for i in idx:
                    plan['shots'][i]['interp'] = 'flow'
                    ss = plan['shot_style'].setdefault(str(i), {})
                    ss['motion_blur'] = min(1.0, ss.get('motion_blur', st['motion_blur']) + 0.25)
                    shots.add(i)
                stages.update(['motion'])
                notes.append('Ruckeln: Zwischenbilder per Fluss und mehr Bewegungsunschärfe in Szenen %s' % ', '.join(str(i + 1) for i in idx))
            elif fx == 'color':
                st['quality_boost'] = True
                st['match_boost'] = st.get('match_boost', 0) + 1
                stages.add('color')
                notes.append('Farbsprünge: Angleichung verstärkt (Stufe %d)' % st['match_boost'])
            elif fx == 'flash':
                st['flash'] *= 0.5
                stages.add('effects')
                notes.append('Blitze reduziert')
            elif fx == 'overload':
                st['budget'] = max(1, st['budget'] - 1)
                st['trans_density'] *= 0.8
                stages.update(['effects', 'transitions'])
                notes.append('weniger Effekte und Übergänge')
            elif fx == 'shadows':
                st['shadow_protect'] = min(1.0, st.get('shadow_protect', 0.0) + 0.5)
                st['contrast'] = st['contrast'] * 0.8
                stages.add('color')
                notes.append('Tiefen aufgehellt, damit dunkle Stellen nicht schwarz werden')
            elif fx == 'sharpen':
                st['sharpen'] *= 0.6
                stages.add('color')
                notes.append('Schärfen reduziert')
        return stages, (sorted(shots) or None), notes

    # ------------------------------------------------------------------ Neues Edit
    def create(self, prompt, song=None, reference=None, persons=None, duration=None, size=None, fps=None, seed=1, check=True,
               max_rounds=2, quality=None, ref_cuts=False, transfer=False):
        """ref_cuts: Schnitte der Vorlage übernehmen (sinnvoll, wenn der Song die Tonspur der Vorlage ist);
        transfer: Filter, Effekte, Übergänge und Kamerabewegung der Vorlage Bild für Bild übertragen"""
        t_all = time.time()
        parsed = language.parse_prompt(prompt, self.known_persons())
        song = self._pick_song(song)
        self.s.p['media'][song]['role'] = 'song'
        persons = persons if persons is not None else parsed['persons']
        mentioned = [w for w in prompt.split() if w[:1].isupper()]
        notes = ['Verstanden: ' + (', '.join(parsed['understood']) or 'nur allgemeiner Wunsch')] + parsed['notes']
        style = styles_mod.blend_styles(parsed['styles'], parsed['overrides'])
        ref_prof = None
        if reference:
            self.s.p['media'][reference]['role'] = 'reference'
            ref_prof = cached('reference', self.s.p['media'][reference]['path'], analyze_reference, self.cache)
            rs = ref_prof['style']
            for k, v in rs.items():
                if k == 'transition_weights':
                    from ..transitions import REGISTRY as _TR
                    tw = {}
                    for t, w in v.items():                              # Namen der Vorlagen-Analyse -> Übergänge der Engine
                        t = {'zoom': 'zoom_in'}.get(t, t)
                        if t != 'cut' and t in _TR:
                            tw[t] = tw.get(t, 0.0) + w
                    if tw:
                        style['transitions'] = tw
                    style['trans_density'] = 0.5 * style['trans_density'] + 0.5 * (1 - v.get('cut', 0.5))
                elif k in style and k not in parsed['overrides']:
                    style[k] = 0.4 * style[k] + 0.6 * v
            if 'look' not in parsed['overrides']:                     # Farbstimmung der Vorlage
                bw = (ref_prof.get('bw_share') or {}).get('value') or 0
                colf = (ref_prof.get('colorfulness') or {}).get('value')
                if bw > 0.5:
                    style['look'] = 'Schwarz-Weiß Kontrast'
                elif colf is not None and colf < 25:
                    style['look'] = 'Vintage'
                    style['saturation'] = min(style.get('saturation', 0.0), -0.25)
            style = styles_mod.clamp(style)
            notes.append('Vorlage gemessen: %.1f Schnitte/s, Zoom %.4f/Bild, Shake %.4f, Übergänge %s (Übergangsarten geschätzt)' % (
                ref_prof['cut_rate']['value'], ref_prof['zoom_rate']['value'], ref_prof['shake']['value'], ref_prof['transition_mix']['value']))
        analyses = self.media_analyses()
        if not analyses:
            raise AgentError('Keine Clips zum Schneiden im Projekt.')
        if persons:
            ok = [mid for mid in analyses if set(p.lower() for p in self.s.p['media'][mid].get('tags', {}).get('person', [])) & set(p.lower() for p in persons)]
            if not ok:
                raise AgentError('Für %s ist kein Clip markiert. Bitte angeben, wer auf welchen Clips zu sehen ist '
                                 '(Personen werden bewusst nicht per Gesichtserkennung bestimmt).' % ', '.join(persons))
        music = self.music_analysis(song)
        size = size or parsed['size']
        settings = {}
        if size:
            settings.update(width=size[0], height=size[1])
        if fps:
            settings['fps'] = fps
        opts = {'song': song, 'duration': duration or parsed['duration'], 'persons': persons, 'sections': parsed['sections'], 'style': style,
                'quality': quality, 'short': True}
        if ref_cuts and ref_prof:
            opts['cuts'] = list(ref_prof['cuts']['value'] or [])
        xfer = None
        if transfer and ref_prof:
            from ..analysis.transfer import transfer_profile
            t_x = time.time()
            prof = transfer_profile(self.s.p['media'][reference]['path'], cuts=opts.get('cuts') or ref_prof['cuts']['value'],
                                    duration=opts['duration'])
            os.makedirs(self.s.dir, exist_ok=True)
            with open(os.path.join(self.s.dir, 'transfer.json'), 'w', encoding='utf-8') as fh:
                json.dump(prof, fh)
            xfer = {'file': 'transfer.json', 'strength': 1.0}
            opts['transfer'] = True
            if ref_cuts:                                               # verfeinerte Schnitte (auch hinter Schwarzbildern)
                opts['cuts'] = [round(b / float(prof['fps']), 4) for b in prof['bounds'][1:-1]]
                opts['ref_speed'] = prof.get('speed')                  # Tempo je Szene
                opts['ref_dissolves'] = prof.get('dissolves')          # Überblendungen an Schnitten
                opts['ref_flow'] = prof.get('flow_scene')              # Bewegungstempo je Szene (Zeitlupe)
            self.say('Vorlage Bild für Bild vermessen (%d Bilder, %.1f s)' % (prof['n'], time.time() - t_x))
            try:                                                       # Effektbibliothek wächst mit jeder Vorlage
                from .. import transfer_presets as tp
                from ..media import fingerprint
                ref_name = 'Vorlage %s' % fingerprint(self.s.p['media'][reference]['path'])[:6]
                names = tp.save(self.s.lib.root, tp.extract(prof, ref_name))
                self.say('%d Übergänge der Vorlage in die Effektbibliothek gelegt' % len(names))
            except Exception as e:                                     # Bibliothek ist Zugabe, darf den Edit nicht stoppen
                self.say('Effektbibliothek nicht erweitert: %s' % e)
        notes.append('Stil: ' + styles_mod.describe(style))

        def apply(p):
            for k, v in settings.items():
                p['settings'][k] = v
            d = Director(self.s, analyses, music, opts)
            plan = d.plan(seed=seed)
            d.build(plan, text=parsed['text'])
            from .. import reconstruct
            if xfer:
                # Vorlage als bearbeitbare Spuren: Kamera, Balken, Unschärfe, Glitch, Licht & Farbe mit Keyframes
                from ..calibrate import learned_defaults
                learned = learned_defaults(self.s.lib.root)            # was frühere Abgleiche gelernt haben
                info = reconstruct.build_tracks(p, prof, reference=reference, learned=learned)
                if learned:
                    d.log.append('Gelernte Startwerte aus %d Abgleichen genutzt' % learned['n'])
                d.log.append('Vorlage als Spuren angelegt: %d Szenen, %d Keyframes (alles in der Timeline änderbar)' % (
                    info['scenes'], info['keyframes']))
            else:
                p.pop('transfer', None)
                p.pop('reference', None)
                reconstruct.remove_tracks(p)
                if parsed.get('library_transitions'):                # gelernte Übergänge aus früheren Vorlagen
                    used = reconstruct.apply_library(p, self.s.lib.root)
                    d.log.append('%d Übergänge aus der Effektbibliothek eingesetzt (%s)' % (
                        len(used), ', '.join(sorted({u['preset'] for u in used})) or 'Bibliothek leer'))
            p['ai'] = {'plan': plan, 'prompt': prompt, 'opts': {k: v for k, v in opts.items() if k != 'style'}, 'reference': reference,
                       'ref_style': ref_prof['style'] if ref_prof else None, 'history': [{'type': 'create', 'text': prompt}]}
            return d.log
        notes += self.s.bulk('KI: neues Edit', apply)
        return self._finish(notes, check, max_rounds, analyses, music, opts, 'v_neu', t_all)

    # ------------------------------------------------------------------ Änderungen
    def instruct(self, text, check=True, max_rounds=1):
        t_all = time.time()
        p = self.s.p
        if not p.get('ai', {}).get('plan'):
            raise AgentError('Noch kein KI-Edit in diesem Projekt (erst create).')
        plan = copy.deepcopy(p['ai']['plan'])
        ch = None
        how = 'Offline-Sprachverständnis'
        from . import llm
        if llm.available():
            r = llm.parse_change(text, plan)
            if r and not r.get('error') and not r['unknown']:
                ch, how = r, 'Claude (Sprachmodell)'
            elif r and r.get('error'):
                self.say('Sprachmodell nicht nutzbar (%s), nehme das Offline-Verständnis' % r['error'])
        if ch is None:
            ch = language.parse_change(text, len(plan['shots']))
        if ch['unknown']:
            return {'changed': False, 'message': 'Nicht verstanden: „%s“. Beispiele: „weniger Shakes“, „Übergänge flüssiger“, '
                                                 '„nur das Coloring anders“, „Clip 3 tauschen“, „Drop stärker“.' % text}
        scope_shots = self._scope_shots(plan, ch['scope'])
        changes = ch['changes']
        if ch['only']:
            changes = [c for c in changes if any(c['aspect'].startswith(o) or (o == 'color' and c['aspect'] in (
                'darkness', 'warmth', 'saturation', 'bw', 'contrast', 'sharpen', 'glow', 'grain', 'vignette', 'color_other')) for o in ch['only'])] or changes
        stages, reseed, variant = apply_changes(plan, changes, scope_shots, p['ai'].get('ref_style'))
        if 'cuts' in ch['locks'] or scope_shots is not None:
            stages.discard('cuts')
            stages.discard('segment')
        if 'clips' in ch['locks']:
            stages.discard('clips')
        if ch['only'] == ['color']:
            stages = {'color'}
        analyses = self.media_analyses()
        music = self.music_analysis(p['ai']['opts']['song'])
        opts = dict(p['ai']['opts'], style=plan['style'])
        notes = ['Verstanden (%s): ' % how + ', '.join(ch['understood']), 'Bereich: ' + self._scope_text(ch['scope'], scope_shots),
                 'neu berechnet: ' + ', '.join(sorted(stages))]
        seed = plan.get('seed', 1) + (7 if reseed else 0)
        prev_clips = {c.get('ai_shot'): c for t in p['tracks'] if t.get('ai_role') == 'video' for c in t['clips']}

        def apply(pp):
            d = Director(self.s, analyses, music, opts)
            newplan = d.plan(prev=plan, stages=tuple(s for s in ALL_STAGES if s in stages), only=set(scope_shots) if scope_shots is not None else None,
                             seed=seed, color_variant=variant)
            keep = None
            if scope_shots is not None and 'cuts' not in stages:
                keep = {i: prev_clips[i] for i in range(len(newplan['shots'])) if i not in scope_shots and i in prev_clips}
                if 'color' in stages:                             # Look gilt global, Angleichung je Szene bleibt
                    pass
            d.build(newplan, keep_clips=keep, text=None)
            pp['ai']['plan'] = newplan
            pp['ai']['history'].append({'type': 'change', 'text': text, 'stages': sorted(stages), 'scope': ch['scope']})
            return d.log
        notes += self.s.bulk('KI: ' + text[:40], apply)
        return self._finish(notes, check, max_rounds, analyses, music, opts, 'v_aenderung', t_all, instruction=text)

    def _scope_shots(self, plan, scope):
        n = len(plan['shots'])
        if scope['type'] == 'shots':
            return [min(max(1, s), n) - 1 for s in scope['shots']]
        if scope['type'] == 'time':
            return [s['i'] for s in plan['shots'] if s['end'] > scope['from'] and s['start'] < scope['to']] or None
        if scope['type'] == 'part':
            D = plan['duration']
            d0 = plan['drops'][0] if plan.get('drops') else D * 0.5
            if scope['part'] == 'start':
                return [s['i'] for s in plan['shots'] if s['start'] < min(d0, D * 0.5)]
            if scope['part'] == 'end':
                return [s['i'] for s in plan['shots'] if s['start'] >= D * 0.5]
            if scope['part'] == 'drop':
                return [s['i'] for s in plan['shots'] if d0 - 0.01 <= s['start'] < d0 + 4.0]
            if scope['part'] == 'build':
                return [s['i'] for s in plan['shots'] if d0 - 4.0 <= s['start'] < d0]
        return None

    def _scope_text(self, scope, shots):
        if shots is None:
            return 'ganzes Edit'
        return 'Szenen %s' % ', '.join(str(i + 1) for i in shots)

    # ------------------------------------------------------------------ Abschluss: prüfen, verbessern, Version
    def _finish(self, notes, check, max_rounds, analyses, music, opts, label, t_all, instruction=None):
        q = None
        rounds = 0
        preview = None
        while check:
            preview, rep, q = self._check(self.s.p['ai']['plan'], label + '_%d' % rounds)
            fixable = [f for f in q['findings'] if f.get('fix') and f['severity'] in ('error', 'warn')]
            if not fixable or rounds >= max_rounds:
                break
            plan = copy.deepcopy(self.s.p['ai']['plan'])
            stages, shots, fx_notes = self._fixes(plan, q)
            if not stages:
                break
            notes += ['Selbstkorrektur: ' + n for n in fx_notes]
            prev_clips = {c.get('ai_shot'): c for t in self.s.p['tracks'] if t.get('ai_role') == 'video' for c in t['clips']}

            def apply(pp, plan=plan, stages=stages, shots=shots):
                d = Director(self.s, analyses, music, dict(opts, style=plan['style']))
                newplan = d.plan(prev=plan, stages=tuple(s for s in ALL_STAGES if s in stages), only=set(shots) if shots else None)
                keep = {i: prev_clips[i] for i in range(len(newplan['shots'])) if shots and i not in shots and i in prev_clips} or None
                d.build(newplan, keep_clips=keep)
                pp['ai']['plan'] = newplan
                return d.log
            self.s.bulk('KI: Selbstkorrektur', apply)
            rounds += 1
        meta = self.s.call('save_version', note=(instruction or self.s.p['ai'].get('prompt', ''))[:200], author='ki')
        self.s.lib.update_version(self.s.p['id'], meta['v'], decisions=notes, qa=q, preview=preview, seconds=round(time.time() - t_all, 1))
        return {'changed': True, 'version': meta['v'], 'notes': notes, 'qa': q, 'preview': preview, 'seconds': round(time.time() - t_all, 1)}
