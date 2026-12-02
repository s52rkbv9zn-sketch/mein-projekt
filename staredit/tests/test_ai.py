"""KI-Teil: Musik-Analyse, Sprachverständnis, Stile, Regisseur + Agent (Ende-zu-Ende mit Prüfung), Bereichs-Änderungen."""
import subprocess

import numpy as np
import pytest

from staredit import model
from staredit.ai import language, styles
from staredit.analysis.audio import analyze_music
from staredit.analysis.video import analyze_clip


def test_music_analysis_finds_tempo_beats_and_drop(media_dir):
    m = analyze_music(str(media_dir / 'beat_120bpm.wav'))
    assert abs(m['bpm'] - 120) < 3 or abs(m['bpm'] - 60) < 2 or abs(m['bpm'] - 240) < 5
    d = np.diff(m['beats'])
    assert np.median(d) == pytest.approx(60.0 / m['bpm'], rel=0.05)
    hits = [b for b in m['beats'] if min(abs(b - (0.25 + 0.5 * k)) for k in range(16)) < 0.04]
    assert len(hits) >= 0.8 * len([b for b in m['beats'] if b < 8])
    assert m['drops'] and abs(m['drops'][0]['t'] - 4.25) < 0.6


def test_language_prompt_and_changes():
    p = language.parse_prompt('Mach ein smoothes Felix Edit, am Anfang langsam, dann mit dem Drop dynamischer, kleine Shakes, '
                              'Motion Blur, dunkles scharfes Coloring, nicht überladen', known_persons=['Felix', 'Hyunjin'])
    assert p['persons'] == ['Felix'] and 'smooth' in p['styles']
    assert p['sections'] == {'start': 0.3, 'drop': 0.9}
    assert p['overrides']['shake'] < 0.3 and p['overrides']['motion_blur'] > 0.7 and p['overrides']['budget'] == 3
    c = language.parse_change('Weniger Shakes', 10)
    assert c['changes'][0]['aspect'] == 'shake' and c['changes'][0]['delta'] < 0
    c = language.parse_change('Ändere nur Clip 3', 10)
    assert c['scope'] == {'type': 'shots', 'shots': [3]} and c['changes'][0]['aspect'] == 'shot_other'
    c = language.parse_change('Lass den Schnitt, aber verändere die Bewegungen', 10)
    assert 'cuts' in c['locks'] and c['changes'][0]['aspect'] == 'motion_other'
    c = language.parse_change('Mach den zweiten Teil deutlich schneller', 10)
    assert c['scope'] == {'type': 'part', 'part': 'end'} and c['changes'][0]['aspect'] == 'speed'
    assert language.parse_change('Blabla', 10)['unknown']


def test_styles_blend_and_clamp():
    s = styles.blend_styles({'aggressive': 1.0}, {'shake': 2.0})
    assert s['shake'] == 1.0 and s['energy'] > 0.8
    calm = styles.blend_styles({'dreamy': 1.0})
    assert calm['shake'] < 0.1 and abs(sum(calm['transitions'].values()) - 1) < 1e-6


@pytest.fixture(scope='module')
def long_media(tmp_path_factory):
    d = tmp_path_factory.mktemp('long')
    for name, src in (('p1.mp4', 'testsrc2'), ('p2.mp4', 'smptehdbars'), ('p3.mp4', 'mandelbrot')):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', '%s=size=480x270:rate=30' % src, '-t', '9',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(d / name)], check=True)
    return d


def test_clip_analysis(long_media):
    a = analyze_clip(str(long_media / 'p1.mp4'))
    assert a['kind'] == 'video' and a['segments'] and 0 <= a['segments'][0]['quality'] <= 1
    assert abs(a['duration'] - 9) < 0.2 and 'samples' in a


def test_agent_create_check_and_scoped_change(lib, media_dir, long_media):
    from staredit.tools import Session
    from staredit.ai.agent import EditAgent
    s = Session.new(lib, 'KI-Test', 270, 480, 30)
    for n in ('p1.mp4', 'p2.mp4', 'p3.mp4'):
        s.call('import_media', path=str(long_media / n), person='Testperson')
    song = s.call('import_media', path=str(media_dir / 'beat_120bpm.wav'))['media']
    ag = EditAgent(s, preview_width=180)
    r = ag.create('Mach ein smoothes Testperson Edit mit gutem Drop und Velocity', song=song, check=True, max_rounds=1)
    assert r['version'] == 1 and r['qa']['score'] >= 60
    vt = next(t for t in s.p['tracks'] if t.get('ai_role') == 'video')
    clips = sorted(vt['clips'], key=lambda c: c['start'])
    assert len(clips) >= 4
    for a, b in zip(clips, clips[1:]):
        assert a['media'] != b['media']                                    # nie zweimal derselbe Clip hintereinander
        assert abs(model.clip_end(a) - b['start']) < 1e-3                  # lückenlos
    beats = [m['t'] for m in s.p['markers'] if m['kind'] in ('beat', 'downbeat', 'drop')]
    for c in clips[1:]:
        assert min(abs(c['start'] - b) for b in beats) <= 1.5 / 30          # Schnitte auf Schlägen
    assert not [f for f in r['qa']['findings'] if f['code'] == 'borders']
    before = {c['ai_shot']: c for c in clips}
    r2 = ag.instruct('Ändere nur Clip 2', check=False)
    assert r2['changed'] and r2['version'] == 2
    after = {c['ai_shot']: c for c in next(t for t in s.p['tracks'] if t.get('ai_role') == 'video')['clips']}
    changed = [i for i in before if before[i] != after.get(i)]
    assert changed == [1]
    r3 = ag.instruct('Weniger Shakes und mach die Übergänge flüssiger', check=False)
    assert r3['changed'] and 'motion' in ' '.join(r3['notes'])
    assert not ag.instruct('Blabla', check=False)['changed']
    vs = s.call('list_versions')
    assert [v['author'] for v in vs] == ['ki', 'ki', 'ki']


def test_cover_factor_detects_borders(session):
    from staredit.compositor import Renderer
    s, ids = session, session.ids
    c = s.call('add_clip', track=ids['video'], media=ids['a'], start=0, dur=1.0)['clip']
    _, clip = model.find_clip(s.p, c)
    r = Renderer(s.p, scale=0.25)
    m = s.p['media'][ids['a']]
    assert r.cover_factor(clip, 0.0, m['width'], m['height'], m) == pytest.approx(1.0, abs=1e-3)
    clip['transform']['rotation'] = 8.0
    assert r.cover_factor(clip, 0.0, m['width'], m['height'], m) > 1.05


def test_llm_answer_mapping_without_network():
    """Claude-Anbindung: Antwort-Format -> Absichten (ohne Netz, mit nachgebauter Antwort)"""
    import json
    from types import SimpleNamespace
    from staredit.ai import llm
    answer = {'understood': True, 'message': '', 'locks': ['cuts'], 'only': [],
              'scope': {'type': 'shots', 'part': 'none', 'from_s': 0, 'to_s': 0, 'shots': [2]},
              'changes': [{'aspect': 'shake', 'direction': 'less', 'amount': 0.6, 'value': 0},
                          {'aspect': 'warmth', 'direction': 'more', 'amount': 0.3, 'value': 0},
                          {'aspect': 'color_other', 'direction': 'other', 'amount': 0, 'value': 0}]}

    class FakeMessages:
        def create(self, **kw):
            assert kw['model'] == llm.MODEL and kw['output_config']['format']['type'] == 'json_schema'
            assert kw['fallbacks'] == 'default'
            return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text=json.dumps(answer))])
    fake = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
    try:
        import anthropic  # noqa: F401
    except ImportError:
        import sys, types
        mod = types.ModuleType('anthropic')
        for n in ('APIConnectionError', 'RateLimitError', 'APIStatusError'):
            setattr(mod, n, type(n, (Exception,), {}))
        sys.modules['anthropic'] = mod
    r = llm.parse_change('Szene 2 weniger wackeln, wärmer, anderes Coloring, Schnitt lassen', plan=None, client=fake)
    assert not r['unknown'] and r['scope'] == {'type': 'shots', 'shots': [2]} and r['locks'] == ['cuts']
    kinds = {c['aspect']: c for c in r['changes']}
    assert kinds['shake']['delta'] == -0.6 and kinds['warmth']['mode'] == 'add' and 'color_other' in kinds


def _moving_frames(n=24, H=360, W=640, seed=3):
    """bewegter, unruhiger Hintergrund (Kamerafahrt über Rauschen) mit einer Person-ähnlichen hellen Fläche"""
    rng = np.random.default_rng(seed)
    big = (rng.random((H + 40, W * 2)) * 255).astype(np.uint8)
    big = np.stack([big] * 3, -1)
    import cv2
    big = cv2.GaussianBlur(big, (0, 0), 2.0)
    out = []
    for i in range(n):
        f = big[20:20 + H, i * 12:i * 12 + W].copy()
        cv2.ellipse(f, (W // 2 + 4 * i, H // 2), (60, 90), 0, 0, 360, (200, 170, 150), -1)
        out.append(f)
    return np.stack(out)


def test_caption_bands_find_subtitles_with_time_and_ignore_texture():
    import cv2
    from staredit.analysis.video import caption_bands, layout_breaks
    fr = _moving_frames()
    H, W = fr.shape[1:3]
    for i in range(8, 16):                                   # Untertitel nur von 2,67 s bis 5,0 s, unten mittig (weiß, schwarz umrandet)
        for col, th in (((0, 0, 0), 6), ((255, 255, 255), 2)):
            cv2.putText(fr[i], 'HYUNJIN is so cool today', (150, int(0.915 * H)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, th)
    times = np.arange(len(fr)) / 3.0
    bands = caption_bands(fr, times)
    assert len(bands) == 1, bands
    y0, y1, t0, t1, x0, x1 = bands[0]
    assert 0.8 < y0 < 0.87 and 0.92 < y1 < 0.98
    assert 2.2 < t0 < 2.8 and 4.9 < t1 < 5.5
    assert x0 < 0.3 and x1 > 0.6
    # Bild-Brüche: Video wird in zwei Bildern kleiner (schwarze Ränder links und rechts)
    fr2 = fr.copy()
    fr2[20:22, :, :25] = 0
    fr2[20:22, :, W - 25:] = 0
    br = layout_breaks(fr2)
    assert list(np.flatnonzero(br)) == [20, 21]


def test_make_one_command_reference_to_video(tmp_path, media_dir, long_media):
    """Vorlage (Hochformat, mit Ton) + Clips + Wunsch -> fertiges Video in einem Befehl; Größe und Länge wie die Vorlage"""
    import subprocess as sp
    from staredit.__main__ import main
    from staredit.render import probe_output
    ref = tmp_path / 'vorlage.mp4'
    sp.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=360x640:rate=30:duration=6', '-i',
            str(media_dir / 'beat_120bpm.wav'), '-t', '6', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(ref)],
           check=True)
    out = tmp_path / 'fertig.mp4'
    rc = main(['--lib', str(tmp_path / 'lib'), 'make', 'smoothes Edit mit Hyunjin', '--clips', str(long_media / 'p1.mp4'),
               str(long_media / 'p2.mp4'), '--person', 'Hyunjin', '--ref', str(ref), '--out', str(out), '--res', '360p', '--no-check'])
    assert rc == 0 and out.exists()
    st = {s['codec_type']: s for s in probe_output(str(out))}
    assert int(st['video']['width']) == 360 and int(st['video']['height']) == 640
    assert abs(float(st['video']['duration']) - 6.0) < 0.2 and 'audio' in st


def test_reference_transfer_black_bw_and_zoom(tmp_path):
    """Vorlage Bild für Bild: Schwarzbild bleibt schwarz, Schwarz-Weiß-Bilder werden farblos, Zoom-Stoß wird übertragen"""
    import subprocess as sp
    import cv2
    from staredit.analysis.transfer import transfer_profile
    from staredit.reftransfer import RefTransfer
    rng = np.random.default_rng(5)
    S = 256
    base = cv2.GaussianBlur((rng.random((S, S, 3)) * 255).astype(np.uint8), (0, 0), 3)
    for k in range(12):
        cv2.circle(base, (int(rng.integers(20, 236)), int(rng.integers(20, 236))), int(rng.integers(8, 30)),
                   tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    frames = []
    for i in range(30):
        f = base.copy()
        if i >= 20:
            M = cv2.getRotationMatrix2D((S / 2, S / 2), 0, 1.03 ** (i - 19))
            f = cv2.warpAffine(base, M, (S, S), borderMode=cv2.BORDER_REFLECT)
        if i == 10:
            f = np.zeros_like(base)
        if 5 <= i < 8:                                       # geteiltes Bild: obere Hälfte schwarz
            f = f.copy()
            f[:S // 2] = 0
        if 15 <= i < 20:
            g = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
            f = np.stack([g] * 3, -1)
        frames.append(f)
    ref = tmp_path / 'vorlage.mp4'
    p = sp.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (S, S), '-r', '30', '-i', '-',
                  '-c:v', 'libx264', '-crf', '10', '-pix_fmt', 'yuv420p', str(ref)], stdin=sp.PIPE)
    p.stdin.write(np.stack(frames).tobytes())
    p.stdin.close()
    p.wait()
    prof = transfer_profile(str(ref), cuts=[])
    rt = RefTransfer(prof, 320, 320)
    img = np.zeros((320, 320, 3), np.float32)
    img[..., 0] = np.linspace(0.2, 0.9, 320)[None, :]
    img[..., 1] = 0.4
    img[..., 2] = np.linspace(0.8, 0.1, 320)[:, None]
    assert rt.apply(img, 10 / 30.0).mean() < 0.05
    half = rt.apply(img, 6 / 30.0)
    assert half[:140].mean() < 0.08 and half[180:].mean() > 0.2
    lab = cv2.cvtColor(rt.apply(img, 17 / 30.0), cv2.COLOR_RGB2LAB)
    assert np.abs(lab[..., 1]).mean() < 4 and np.abs(lab[..., 2]).mean() < 4
    sc = np.sqrt(abs(np.linalg.det(rt.M[29][:2, :2])))
    assert sc > 1.15


def test_reference_transfer_never_shows_borders():
    """auch bei sehr großer Bewegung der Vorlage deckt das Bild immer die ganze Fläche (keine gestreckten Ränder)"""
    from staredit.reftransfer import RefTransfer, MAX_PREZOOM, _cover
    n = 20
    cam = [[0.0, 0.0, 1.0, 0.0, 0.0]] + [[0.06, 0.03, 0.97, 2.0, 0.001]] * (n - 1)     # starker Schwenk + Rauszoomen + Drehung
    prof = {'fps': 30, 'n': n, 'bounds': [0, n], 'tone': [[5, 25, 50, 75, 95, 0, 5, 0, 5]] * n, 'fx': [0.0] * n,
            'rel': [[1.0, 1.0]] * n, 'cam': cam, 'dark': [False] * n, 'bars': {}}
    rt = RefTransfer(prof, 320, 320)
    for M in rt.M:
        assert _cover(M, 1.0) <= 1.0 + 1e-3                     # Abdeckung gegeben
        assert np.sqrt(abs(np.linalg.det(M[:2, :2]))) <= MAX_PREZOOM * 1.6


def test_reference_speed_dissolve_glitch_and_60fps(tmp_path):
    """Vorlage mit ruhiger Szene (Zeitlupe), Überblendung am Schnitt und RGB-Glitch; 60-fps-Ausgabe läuft flüssig"""
    import subprocess as sp
    import cv2
    from staredit.analysis.transfer import transfer_profile
    from staredit.reftransfer import RefTransfer
    rng = np.random.default_rng(7)
    S = 256

    def scene(seed):                                    # natürliches Bild: Kanäle hängen zusammen (Helligkeit + Tönung)
        r = np.random.default_rng(seed)
        g = cv2.GaussianBlur((r.random((S + 80, S + 80)) * 255).astype(np.uint8), (0, 0), 2)
        for k in range(15):
            cv2.circle(g, (int(r.integers(10, S + 70)), int(r.integers(10, S + 70))), int(r.integers(6, 24)), int(r.integers(0, 255)), -1)
        return np.clip(np.stack([g * 1.0, g * 0.9, g * 0.8], -1), 0, 255).astype(np.uint8)
    A, B = scene(1), scene(2)
    frames = []
    for i in range(60):
        if i < 30:
            f = A[10 + i // 3:10 + i // 3 + S, 10:10 + S].copy()             # langsame Bewegung
        else:
            o = 2 + (i - 30) * 2
            f = B[o:o + S, o:o + S].copy()                                    # schnelle Bewegung
        if 28 <= i <= 31:                                                     # Überblendung über den Schnitt
            w = (i - 27) / 5.0
            g = B[2:2 + S, 2:2 + S]
            f = (A[10 + i // 3:10 + i // 3 + S, 10:10 + S] * (1 - w) + g * w).astype(np.uint8)
        if i in (45, 46):                                                     # Glitch: Rot und Blau versetzt
            f = f.copy()
            f[..., 0] = np.roll(f[..., 0], -4, axis=1)
            f[..., 2] = np.roll(f[..., 2], 4, axis=1)
        frames.append(f)
    ref = tmp_path / 'vorlage.mp4'
    p = sp.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (S, S), '-r', '30', '-i', '-',
                  '-c:v', 'libx264', '-crf', '8', '-pix_fmt', 'yuv444p', str(ref)], stdin=sp.PIPE)
    p.stdin.write(np.stack(frames).tobytes())
    p.stdin.close()
    p.wait()
    prof = transfer_profile(str(ref), cuts=[1.0])
    assert prof['bounds'][1] in (29, 30, 31)
    sp0, sp1 = prof['speed'][0], prof['speed'][1]
    v0 = sp0 if not isinstance(sp0, list) else np.median([v for _, v in sp0])
    v1 = sp1 if not isinstance(sp1, list) else np.median([v for _, v in sp1])
    assert v0 < v1                                                             # ruhige Szene langsamer als schnelle
    assert str(prof['bounds'][1]) in prof['dissolves']
    assert abs(prof['rgb'][45][0]) >= 1.5 or abs(prof['rgb'][46][0]) >= 1.5
    rt = RefTransfer(prof, 256, 256)
    rt.step = 0.5                                                              # 60 fps
    i, u = rt.position(40.5 / 30.0)
    assert u > 0.4 and i == 40


def test_compare_reference_with_itself(tmp_path, media_dir):
    """Vergleich einer Vorlage mit sich selbst: Schnitte genau, Bewegung 100 %, kein Ton-Versatz"""
    import subprocess as sp
    from staredit.ai.compare import compare, summary_de
    ref = tmp_path / 'v.mp4'
    sp.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=size=320x320:rate=30:duration=2', '-f', 'lavfi', '-i',
            'mandelbrot=size=320x320:rate=30', '-i', str(media_dir / 'beat_120bpm.wav'), '-filter_complex',
            '[0:v][1:v]concat=n=2:v=1:a=0,trim=duration=4[v]', '-map', '[v]', '-map', '2:a', '-t', '4', '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(ref)], check=True)
    rep = compare(str(ref), str(ref), bounds=[60])
    assert rep['cut_timing_frames']['within_1'] == 1
    assert rep['audio_lag_ms'] == 0
    assert rep['wobble_edit'] == rep['wobble_ref']
    assert 'Schnitte genau getroffen: 1 von 1' in summary_de(rep)
