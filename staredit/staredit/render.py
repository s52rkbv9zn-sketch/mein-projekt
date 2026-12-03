"""Export: MP4/MOV, H.264/HEVC, 720p bis 4K, 24-60 fps, CRF oder Bitrate, Ton synchron, Fortschritt, Abbruch,
Fehlermeldungen. Mehrere Prozesse rendern Teilstücke gleichzeitig (gleiche Encoder-Einstellungen, verlustfrei verbunden)."""
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from . import audio
from .compositor import Renderer
from .model import project_duration, validate

RES_PRESETS = {'720p': 720, '1080p': 1080, '1440p': 1440, '4k': 2160, '2160p': 2160, '540p': 540, '360p': 360}
FPS_CHOICES = (24, 25, 30, 50, 60)


class RenderError(Exception):
    pass


class Cancelled(Exception):
    pass


def export_settings(project, resolution=None, fps=None, codec='h264', container='mp4', bitrate=None, crf=None, preset='medium',
                    audio_bitrate='192k', workers=None, preview=False):
    s = project['settings']
    short = min(s['width'], s['height'])
    if resolution in (None, 'project'):
        scale = 1.0
    elif isinstance(resolution, str) and resolution.lower() in RES_PRESETS:
        scale = RES_PRESETS[resolution.lower()] / float(short)
    elif isinstance(resolution, (int, float)):
        scale = float(resolution)
    else:
        raise ValueError('Auflösung %r unbekannt (%s)' % (resolution, ', '.join(RES_PRESETS)))
    W = max(2, int(round(s['width'] * scale / 2)) * 2)
    H = max(2, int(round(s['height'] * scale / 2)) * 2)
    if codec not in ('h264', 'hevc'):
        raise ValueError('Codec %r unbekannt (h264, hevc)' % codec)
    if container not in ('mp4', 'mov'):
        raise ValueError('Container %r unbekannt (mp4, mov)' % container)
    return {'width': W, 'height': H, 'scale': W / float(s['width']), 'fps': float(fps or s['fps']), 'codec': codec, 'container': container,
            'bitrate': bitrate, 'crf': crf if crf is not None else (18 if codec == 'h264' else 20), 'preset': preset,
            'audio_bitrate': audio_bitrate, 'workers': workers or max(1, min(4, os.cpu_count() or 1)), 'preview': preview}


def _video_args(es):
    if es['codec'] == 'h264':
        a = ['-c:v', 'libx264', '-preset', es['preset'], '-pix_fmt', 'yuv420p', '-profile:v', 'high']
    else:
        a = ['-c:v', 'libx265', '-preset', es['preset'], '-pix_fmt', 'yuv420p', '-tag:v', 'hvc1', '-x265-params', 'log-level=error']
    if es['bitrate']:
        br = str(es['bitrate'])
        a += ['-b:v', br, '-maxrate', br, '-bufsize', br]
    else:
        a += ['-crf', str(es['crf'])]
    # Schlüsselbild am Anfang jedes Teilstücks; GOP 2 s
    a += ['-g', str(int(es['fps'] * 2)), '-r', '%.6f' % es['fps']]
    return a


def _render_range(project, es, f0, f1, out_path, project_dir, progress_q=None, cancel=None, worker_id=0):
    """Bilder f0..f1-1 rendern und als Videodatei (ohne Ton) schreiben"""
    r = Renderer(project, scale=es['scale'], preview=es['preview'], project_dir=project_dir)
    r.fps = es['fps']
    if (r.W, r.H) != (es['width'], es['height']):
        r.W, r.H = es['width'], es['height']
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (r.W, r.H), '-r', '%.6f' % es['fps'],
           '-i', '-'] + _video_args(es) + ['-an', out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    err = []
    t_err = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    t_err.start()
    try:
        for f in range(f0, f1):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            img = r.frame_u8(f / es['fps'])
            try:
                proc.stdin.write(img.tobytes())
            except BrokenPipeError:
                break
            if progress_q is not None:
                progress_q.put((worker_id, 1))
        proc.stdin.close()
        proc.wait()
        t_err.join(timeout=2)
        if proc.returncode != 0:
            raise RenderError('Encoder-Fehler: ' + (err[0].decode('utf-8', 'replace')[-500:] if err and err[0] else 'unbekannt'))
    except BaseException:
        try:
            proc.kill()
        except Exception:
            pass
        raise
    finally:
        r.close()
    return dict(r.stats)


_WQ = None
_WCANCEL = None


def _init_worker(q, cancel):
    global _WQ, _WCANCEL
    _WQ, _WCANCEL = q, cancel


def _worker(args):
    project, es, f0, f1, out_path, project_dir, wid = args
    try:
        st = _render_range(project, es, f0, f1, out_path, project_dir, _WQ, _WCANCEL, wid)
        return {'ok': True, 'stats': st}
    except Cancelled:
        return {'ok': False, 'cancelled': True}
    except Exception as e:                                             # Fehler an den Hauptprozess melden
        return {'ok': False, 'error': '%s: %s' % (type(e).__name__, e)}


def export(project, out_path, settings=None, progress=None, cancel=None, project_dir=None, start=0.0, end=None, with_audio=True):
    """Video exportieren. progress(done, total, eta_s) wird regelmäßig aufgerufen; cancel = threading.Event.
    Gibt einen Bericht zurück; wirft RenderError oder Cancelled."""
    es = settings or export_settings(project)
    prob = validate(project, strict=False)
    if prob:
        raise RenderError('Projekt fehlerhaft: ' + '; '.join(prob[:5]))
    dur_total = project_duration(project)
    end = dur_total if end is None else min(end, dur_total)
    if end - start <= 0:
        raise RenderError('nichts zu rendern (Dauer %.2f s)' % (end - start))
    f_start, f_end = int(round(start * es['fps'])), int(round(end * es['fps']))
    total = f_end - f_start
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='staredit_')
    t0 = time.time()
    cancel = cancel or threading.Event()
    try:
        n_w = max(1, min(es['workers'], total // 45 or 1))
        bounds = [f_start + (total * i) // n_w for i in range(n_w + 1)]
        parts = [os.path.join(tmp, 'part%02d.%s' % (i, es['container'])) for i in range(n_w)]
        stats = {}
        if n_w == 1:
            done = [0]

            class _Q:
                def put(self, item):
                    done[0] += 1
                    if progress and (done[0] % 3 == 0 or done[0] == total):
                        el = time.time() - t0
                        progress(done[0], total, el / done[0] * (total - done[0]))

            stats = _render_range(project, es, bounds[0], bounds[1], parts[0], project_dir, _Q(), cancel)
        else:
            # frisch gestartete Prozesse (spawn): sicher auch aus Programmen mit Threads (fork kann dort hängen bleiben).
            # ProcessPoolExecutor meldet einen abgestürzten Prozess (z. B. Speicher voll), statt ewig zu warten.
            from concurrent.futures import ProcessPoolExecutor, wait
            from concurrent.futures.process import BrokenProcessPool
            ctx = mp.get_context('spawn')
            q = ctx.Queue()
            mcancel = ctx.Event()
            try:
                with ProcessPoolExecutor(max_workers=n_w, mp_context=ctx, initializer=_init_worker, initargs=(q, mcancel)) as ex:
                    futs = [ex.submit(_worker, (project, es, bounds[i], bounds[i + 1], parts[i], project_dir, i)) for i in range(n_w)]
                    done = 0
                    while True:
                        _, pending = wait(futs, timeout=0.2)
                        if cancel.is_set():
                            mcancel.set()
                        try:
                            while True:
                                q.get_nowait()
                                done += 1
                        except Exception:
                            pass
                        if progress:
                            el = time.time() - t0
                            progress(min(done, total), total, el / max(done, 1) * (total - done) if done else None)
                        if not pending:
                            break
                    res = [f.result() for f in futs]
            except BrokenProcessPool:
                if n_w > 1 and not cancel.is_set():
                    shutil.rmtree(tmp, ignore_errors=True)
                    es2 = dict(es, workers=max(1, n_w // 2))
                    rep = export(project, out_path, es2, progress, cancel, project_dir, start, end, with_audio)
                    rep['note'] = 'Ein Render-Prozess wurde beendet (Speicher?); mit %d Prozessen wiederholt' % es2['workers']
                    return rep
                raise RenderError('Render-Prozess abgestürzt (zu wenig Speicher?)')
            if any(r.get('cancelled') for r in res) or cancel.is_set():
                raise Cancelled()
            errs = [r['error'] for r in res if not r.get('ok')]
            if errs:
                raise RenderError('; '.join(errs))
            for r in res:
                for k, v in (r.get('stats') or {}).items():
                    stats[k] = stats.get(k, 0) + v
        if cancel.is_set():
            raise Cancelled()
        # Teilstücke verbinden
        video = os.path.join(tmp, 'video.' + es['container'])
        if len(parts) == 1:
            shutil.move(parts[0], video)
        else:
            lst = os.path.join(tmp, 'list.txt')
            with open(lst, 'w') as f:
                for p_ in parts:
                    f.write("file '%s'\n" % p_)
            r = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', video], capture_output=True)
            if r.returncode != 0:
                raise RenderError('Teilstücke verbinden: ' + r.stderr.decode('utf-8', 'replace')[-400:])
        dur = total / es['fps']
        audio_info = None
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', video]
        if with_audio:
            x, audio_info = audio.mix(project, duration=end)
            x = x[int(round(start * audio.SR)):]
            if audio_info['sources']:
                wav = audio.write_wav(os.path.join(tmp, 'mix.wav'), x)
                cmd += ['-i', wav, '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', es['audio_bitrate']]
        cmd += ['-c:v', 'copy', '-t', '%.6f' % dur, '-movflags', '+faststart', out_path]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RenderError('Zusammenfügen mit Ton: ' + r.stderr.decode('utf-8', 'replace')[-400:])
        el = time.time() - t0
        rep = {'path': out_path, 'frames': total, 'fps': es['fps'], 'width': es['width'], 'height': es['height'], 'codec': es['codec'],
               'container': es['container'], 'duration': round(dur, 3), 'seconds': round(el, 1), 'ms_per_frame': round(el / max(total, 1) * 1000, 1),
               'bytes': os.path.getsize(out_path), 'workers': n_w, 'audio': audio_info, 'motion_blur_samples': stats.get('samples', 0)}
        if progress:
            progress(total, total, 0.0)
        return rep
    except BaseException:
        if os.path.exists(out_path) and os.path.getmtime(out_path) >= t0:
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def probe_output(path):
    """kurze Prüfung einer exportierten Datei (für Tests und QA)"""
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,duration',
                          '-of', 'json', path], capture_output=True, text=True).stdout
    import json
    return json.loads(out).get('streams', [])
