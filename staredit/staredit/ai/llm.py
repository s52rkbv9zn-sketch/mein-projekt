"""Optionales Sprachmodell (Claude) für freie Anweisungen.

Das eingebaute Sprachverständnis (language.py) arbeitet offline mit Wortlisten. Ist das Paket `anthropic` installiert und
ein Zugang vorhanden (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN oder `ant auth login`), übersetzt Claude freie Sätze in
dieselben geprüften Änderungs-Absichten. Ein einzelner Aufruf mit festem JSON-Schema (strukturierte Ausgabe), kein Agent:
Die Bearbeitung selbst macht weiterhin der StarEdit-Regisseur über die Werkzeug-API. Schlägt etwas fehl (kein Zugang,
Netz, Ablehnung), wird ehrlich auf das Offline-Verständnis zurückgefallen.

Abschalten: STAREDIT_LLM=0. Modell: STAREDIT_LLM_MODEL (Standard claude-opus-5-5).
"""
import json
import os

MODEL = os.environ.get('STAREDIT_LLM_MODEL', 'claude-opus-5-5')

ASPECTS = ['zoom', 'punch', 'shake', 'motion_blur', 'velocity', 'slowmo', 'flash', 'glow', 'grain', 'rgb', 'vignette', 'sharpen', 'contrast',
           'darkness', 'warmth', 'saturation', 'bw', 'intensity', 'transitions_smooth', 'transitions', 'cuts', 'speed', 'drop', 'overload',
           'quality', 'reference', 'color_other', 'clips_other', 'shot_other', 'motion_other', 'transitions_other']

CHANGE_SCHEMA = {
    'type': 'object',
    'properties': {
        'understood': {'type': 'boolean'},
        'message': {'type': 'string'},
        'changes': {'type': 'array', 'items': {
            'type': 'object',
            'properties': {
                'aspect': {'type': 'string', 'enum': ASPECTS},
                'direction': {'type': 'string', 'enum': ['more', 'less', 'off', 'set', 'other']},
                'amount': {'type': 'number'},
                'value': {'type': 'number'},
            },
            'required': ['aspect', 'direction', 'amount', 'value'],
            'additionalProperties': False}},
        'scope': {
            'type': 'object',
            'properties': {
                'type': {'type': 'string', 'enum': ['all', 'part', 'time', 'shots']},
                'part': {'type': 'string', 'enum': ['none', 'start', 'end', 'drop', 'build']},
                'from_s': {'type': 'number'},
                'to_s': {'type': 'number'},
                'shots': {'type': 'array', 'items': {'type': 'integer'}},
            },
            'required': ['type', 'part', 'from_s', 'to_s', 'shots'],
            'additionalProperties': False},
        'locks': {'type': 'array', 'items': {'type': 'string', 'enum': ['cuts', 'clips']}},
        'only': {'type': 'array', 'items': {'type': 'string', 'enum': ['color', 'motion', 'transitions', 'effects', 'velocity']}},
    },
    'required': ['understood', 'message', 'changes', 'scope', 'locks', 'only'],
    'additionalProperties': False,
}

SYSTEM = """You translate a user's request about an existing short music video edit (K-pop fan edits, TikTok/Reels) into change
instructions for an automatic video editor. The user usually writes German. You do not edit anything yourself; you only fill the
JSON schema. Rules:
- aspect meanings: zoom (continuous camera zoom), punch (zoom hits on beats), shake, motion_blur, velocity (speed ramps),
  slowmo, flash (white flashes on accents), glow, grain, rgb (rgb split/glitch accents), vignette, sharpen, contrast,
  darkness (positive = darker image), warmth, saturation, bw (black and white), intensity (overall energy: more dynamic vs calmer),
  transitions_smooth (smoother, more fluid transitions), transitions (more/fewer transitions), cuts (more = cut faster/shorter
  scenes, less = longer scenes), speed (playback faster/slower in a part), drop (make the beat drop stronger), overload (the edit
  is too busy: tone everything down), quality (look higher quality), reference (match the reference video's style),
  color_other / clips_other / motion_other / transitions_other (replace with a different variant), shot_other (re-do the
  scenes in scope).
- direction: more / less change the current amount by `amount` (0.1 = a little, 0.35 = normal, 0.6 = a lot); off sets it to 0;
  set sets it to `value` (0..1); other replaces it with a new variant. Use amount 0 and value 0 where they do not apply.
- scope: the part of the edit the user means. "Anfang/Intro" = part start, "zweiter Teil/Ende/Schluss" = part end,
  "Drop" = part drop, "vor dem Drop" = part build, "Clip/Szene 3" = shots [3] (1-based), "bei Sekunde 5" = time 4.4 to 5.6.
  Otherwise type all, part none, from_s 0, to_s 0, shots [].
- locks: "lass den Schnitt" -> cuts; "gleiche Clips" -> clips. only: "nur das Coloring" -> ["color"] (likewise motion,
  transitions, effects, velocity).
- If the request has nothing you can map, set understood false and explain in `message` (German, one short sentence) what
  kinds of changes are possible. Never invent changes the user did not ask for."""


def available():
    if os.environ.get('STAREDIT_LLM', '1') == '0':
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get('ANTHROPIC_API_KEY') or os.environ.get('ANTHROPIC_AUTH_TOKEN') or os.environ.get('STAREDIT_LLM') == '1')


def _context(plan):
    if not plan:
        return 'Kein Plan vorhanden.'
    shots = ['%d: %.2f-%.2f s' % (s['i'] + 1, s['start'], s['end']) for s in plan.get('shots', [])]
    secs = ['%s %.1f-%.1f s (Intensität %.2f)' % (s['label'], s['start'], s['end'], s.get('intensity', 0)) for s in plan.get('sections', [])]
    st = plan.get('style', {})
    knobs = {k: round(v, 2) for k, v in st.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return 'Länge %.1f s, Drop bei %s s.\nAbschnitte: %s\nSzenen: %s\nStilwerte: %s' % (
        plan.get('duration', 0), plan.get('drops') or '-', '; '.join(secs), ', '.join(shots), json.dumps(knobs))


def to_intents(data):
    """Antwort des Modells -> gleiches Format wie language.parse_change"""
    out = {'changes': [], 'scope': {'type': 'all'}, 'locks': list(data.get('locks') or []), 'only': list(data.get('only') or []),
           'understood': [], 'unknown': not data.get('understood'), 'message': data.get('message', ''), 'source': 'claude'}
    sc = data.get('scope') or {}
    if sc.get('type') == 'part' and sc.get('part') in ('start', 'end', 'drop', 'build'):
        out['scope'] = {'type': 'part', 'part': sc['part']}
    elif sc.get('type') == 'time' and sc.get('to_s', 0) > sc.get('from_s', 0):
        out['scope'] = {'type': 'time', 'from': float(sc['from_s']), 'to': float(sc['to_s'])}
    elif sc.get('type') == 'shots' and sc.get('shots'):
        out['scope'] = {'type': 'shots', 'shots': [int(s) for s in sc['shots'] if int(s) >= 1]}
    for ch in data.get('changes') or []:
        a, d = ch['aspect'], ch['direction']
        amt = float(min(max(ch.get('amount', 0.35) or 0.35, 0.05), 1.0))
        if a not in ASPECTS:
            continue
        if d == 'other' or a.endswith('_other'):
            asp = a if a.endswith('_other') else a + '_other'
            out['changes'].append({'aspect': asp, 'delta': None, 'mode': 'regenerate', 'value': None})
        elif d == 'off':
            out['changes'].append({'aspect': a, 'delta': None, 'mode': 'set', 'value': 0.0})
        elif d == 'set':
            out['changes'].append({'aspect': a, 'delta': None, 'mode': 'set', 'value': float(min(max(ch.get('value', 0.5), 0.0), 1.0))})
        else:
            sign = 1.0 if d == 'more' else -1.0
            mode = 'add' if a in ('warmth', 'saturation') else 'scale'
            out['changes'].append({'aspect': a, 'delta': sign * amt, 'mode': mode, 'value': None})
        out['understood'].append('%s %s' % (a, d))
    if not out['changes'] and not out['unknown']:
        out['unknown'] = True
    return out


def parse_change(text, plan=None, client=None):
    """Freien Änderungswunsch mit Claude verstehen. Gibt Absichten zurück oder None (dann Offline-Verständnis benutzen)."""
    import anthropic
    client = client or anthropic.Anthropic()
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            system=SYSTEM,
            output_config={'effort': 'low', 'format': {'type': 'json_schema', 'schema': CHANGE_SCHEMA}},
            messages=[{'role': 'user', 'content': 'Aktuelles Edit:\n%s\n\nWunsch des Nutzers: %s' % (_context(plan), text)}],
        )
    except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.APIStatusError) as e:
        return {'error': '%s: %s' % (type(e).__name__, getattr(e, 'message', e))}
    if resp.stop_reason == 'refusal':
        return {'error': 'Anfrage abgelehnt'}
    if resp.stop_reason == 'max_tokens':
        return {'error': 'Antwort abgeschnitten'}
    txt = next((b.text for b in resp.content if b.type == 'text'), None)
    if not txt:
        return {'error': 'keine Antwort'}
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        return {'error': 'Antwort nicht lesbar'}
    return to_intents(data)
