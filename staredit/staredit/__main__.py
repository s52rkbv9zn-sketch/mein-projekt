"""Kommandozeile:  python -m staredit <befehl> ...   (Bibliothek: --lib ORDNER oder STAREDIT_HOME, Standard ~/StarEdit)

  new NAME [--size 1080x1920] [--fps 30]            neues Projekt
  list                                               Projekte auflisten
  import PID DATEI... [--person NAME]                Medien aufnehmen (Person = wer zu sehen ist)
  auto PID "WUNSCH" [--song MEDIA] [--ref MEDIA] [--duration S] [--no-check] [--ki]
                                                     KI baut ein komplettes Edit (Version, Prüfbericht)
  ask PID "ÄNDERUNG" [--no-check]                    KI ändert das Edit gezielt (neue Version)
  calibrate PID [--rounds 1]                         Edit gegen die Vorlage abgleichen (lernt für den nächsten Nachbau)
  render PID AUSGABE [--res 1080p] [--fps 30] [--codec h264|hevc] [--bitrate 12M]
  versions PID | diff PID A B | restore PID V | undo PID | redo PID | summary PID
  tool PID WERKZEUG '{"arg": ...}'                   beliebiges Werkzeug der API aufrufen
  effects | tools                                    Kataloge
  serve [--port 8765]                                Web-Oberfläche starten
"""
import argparse
import json
import os
import sys

from .library import Library
from .tools import Session, ToolError, tools_catalog


def main(argv=None):
    ap = argparse.ArgumentParser(prog='staredit', description='StarEdit – KI-Videoeditor')
    ap.add_argument('--lib', default=os.environ.get('STAREDIT_HOME'))
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('new')
    a.add_argument('name')
    a.add_argument('--size', default='1080x1920')
    a.add_argument('--fps', type=float, default=30)
    sub.add_parser('list')
    a = sub.add_parser('import')
    a.add_argument('pid')
    a.add_argument('files', nargs='+')
    a.add_argument('--person')
    a = sub.add_parser('auto')
    a.add_argument('pid')
    a.add_argument('prompt')
    a.add_argument('--song')
    a.add_argument('--ref')
    a.add_argument('--duration', type=float)
    a.add_argument('--seed', type=int, default=1)
    a.add_argument('--no-check', action='store_true')
    a.add_argument('--ki', action='store_true', help='KI-Zwischenbilder (RIFE) im finalen Export')
    a = sub.add_parser('make', help='Vorlage + Clips + Wunsch -> fertiges Video (ein Befehl)')
    a.add_argument('prompt')
    a.add_argument('--clips', nargs='+', required=True)
    a.add_argument('--person')
    a.add_argument('--ref', nargs='+', help='Vorlage; mehrere Teile werden der Reihe nach verbunden')
    a.add_argument('--song', help='eigener Song; sonst die Tonspur der Vorlage')
    a.add_argument('--out', required=True)
    a.add_argument('--size', help='z. B. 1080x1920; sonst Seitenverhältnis der Vorlage')
    a.add_argument('--res', default='1080p')
    a.add_argument('--fps', type=float, help='Bildrate; sonst die der Vorlage (24/25/30/50/60)')
    a.add_argument('--duration', type=float)
    a.add_argument('--name')
    a.add_argument('--seed', type=int, default=1)
    a.add_argument('--no-check', action='store_true')
    a.add_argument('--ki', action='store_true', help='KI-Zwischenbilder (RIFE) im Export')
    a.add_argument('--no-compare', action='store_true', help='keinen Vergleich mit der Vorlage am Ende')
    a.add_argument('--keep-end', action='store_true', help='Endkarte der Vorlage nicht weglassen')
    a.add_argument('--no-verify', action='store_true', help='ohne Render-Prüfung/Korrektur am Ende')
    a.add_argument('--no-calibrate', action='store_true', help='ohne Abgleich-Runde (Helligkeit/Unschärfe gegen die Vorlage)')
    a = sub.add_parser('calibrate', help='Edit gegen die Vorlage abgleichen und nachstellen (lernt für den nächsten Nachbau)')
    a.add_argument('pid')
    a.add_argument('--rounds', type=int, default=1)
    a = sub.add_parser('compare', help='Vorlage und Edit vergleichen (Bewegung, Flackern, Wackler, Timing, Ton)')
    a.add_argument('ref')
    a.add_argument('edit')
    a.add_argument('--project', help='Projekt mit Übertragungsprofil (für die Schnitte der Vorlage)')
    a.add_argument('--image', help='Vergleichsbild speichern')
    a = sub.add_parser('bauplan', help='Bauplan der Vorlage (Sekunde -> Effekt -> Keyframes) eines Nachbau-Projekts')
    a.add_argument('pid')
    a = sub.add_parser('pruefen', help='fertiges Video gegen die Vorlage prüfen (Effekte an der richtigen Stelle?), --fix korrigiert')
    a.add_argument('pid')
    a.add_argument('--fix', action='store_true')
    a.add_argument('--rounds', type=int, default=1)
    a.add_argument('--video', help='schon gerendertes Video prüfen')
    a = sub.add_parser('join', help='Teile eines Videos verbinden (z. B. lange Vorlage in mehreren Uploads)')
    a.add_argument('out')
    a.add_argument('parts', nargs='+')
    a = sub.add_parser('ask')
    a.add_argument('pid')
    a.add_argument('text')
    a.add_argument('--no-check', action='store_true')
    a = sub.add_parser('render')
    a.add_argument('pid')
    a.add_argument('out')
    a.add_argument('--res')
    a.add_argument('--fps', type=float)
    a.add_argument('--codec', default='h264')
    a.add_argument('--bitrate')
    a.add_argument('--workers', type=int, default=4)
    for name in ('versions', 'undo', 'redo', 'summary'):
        a = sub.add_parser(name)
        a.add_argument('pid')
    a = sub.add_parser('diff')
    a.add_argument('pid')
    a.add_argument('a')
    a.add_argument('b')
    a = sub.add_parser('restore')
    a.add_argument('pid')
    a.add_argument('v', type=int)
    a = sub.add_parser('tool')
    a.add_argument('pid')
    a.add_argument('name')
    a.add_argument('args', nargs='?', default='{}')
    sub.add_parser('effects')
    sub.add_parser('tools')
    a = sub.add_parser('serve')
    a.add_argument('--port', type=int, default=8765)
    a.add_argument('--host', default='127.0.0.1')
    args = ap.parse_args(argv)
    lib = Library(args.lib)

    def out(x):
        print(json.dumps(x, ensure_ascii=False, indent=1, default=str) if not isinstance(x, str) else x)

    try:
        if args.cmd == 'new':
            w, h = (int(v) for v in args.size.lower().split('x'))
            s = Session.new(lib, args.name, w, h, args.fps)
            s.save()
            out({'project': s.p['id'], 'path': s.dir})
        elif args.cmd == 'list':
            out(lib.list_projects())
        elif args.cmd == 'effects':
            from .effects import catalog
            out({k: [e['type'] for e in v] for k, v in catalog().items()})
        elif args.cmd == 'tools':
            out([{'name': t['name'], 'desc': t['desc']} for t in tools_catalog()])
        elif args.cmd == 'make':
            out(make(lib, args))
        elif args.cmd == 'calibrate':
            s = Session.open(lib, args.pid)
            res = s.call('calibrate', rounds=args.rounds)
            s.save()
            out(res)
        elif args.cmd == 'compare':
            from .ai.compare import compare, summary_de
            bounds, dur = None, None
            if args.project:
                tf = os.path.join(lib.path(args.project), 'transfer.json')
                if os.path.exists(tf):
                    with open(tf, encoding='utf-8') as fh:
                        prof = json.load(fh)
                    bounds, dur = prof['bounds'][1:-1], prof['n'] / float(prof['fps'])
            rep = compare(args.ref, args.edit, bounds, duration=dur, image=args.image)
            print(summary_de(rep), file=sys.stderr)
            out(rep)
        elif args.cmd == 'bauplan':
            s = Session.open(lib, args.pid)
            print(s.call('blueprint')['text'])
        elif args.cmd == 'pruefen':
            s = Session.open(lib, args.pid)
            res = s.call('verify_edit', fix=args.fix, rounds=args.rounds, path=args.video)
            s.save()
            print(res['text'])
        elif args.cmd == 'join':
            from .media import join_videos, probe
            p = join_videos(args.parts, args.out)
            out({'out': p, 'duration': probe(p)['duration']})
        elif args.cmd == 'serve':
            from .server import serve
            serve(lib, args.host, args.port)
        else:
            s = Session.open(lib, args.pid)
            if args.cmd == 'import':
                res = [s.call('import_media', path=f, person=args.person) for f in args.files]
                s.save()
                out(res)
            elif args.cmd == 'auto':
                from .ai.agent import EditAgent
                ag = EditAgent(s, log=lambda m: print('…', m, file=sys.stderr))
                res = ag.create(args.prompt, song=args.song, reference=args.ref, duration=args.duration, seed=args.seed,
                                check=not args.no_check, quality='ki' if args.ki else None)
                s.save()
                out(res)
            elif args.cmd == 'ask':
                from .ai.agent import EditAgent
                ag = EditAgent(s, log=lambda m: print('…', m, file=sys.stderr))
                res = ag.instruct(args.text, check=not args.no_check)
                s.save()
                out(res)
            elif args.cmd == 'render':
                from .render import export, export_settings
                es = export_settings(s.p, resolution=args.res, fps=args.fps, codec=args.codec, bitrate=args.bitrate, workers=args.workers,
                                     container='mov' if args.out.lower().endswith('.mov') else 'mp4')
                last = [0]

                def prog(d, t, eta):
                    pc = int(100 * d / max(t, 1))
                    if pc >= last[0] + 10:
                        last[0] = pc
                        print('… %d %%' % pc, file=sys.stderr)
                out(export(s.p, args.out, es, progress=prog, project_dir=s.dir))
            elif args.cmd == 'versions':
                out(s.call('list_versions'))
            elif args.cmd == 'diff':
                conv = lambda v: v if v == 'aktuell' else int(v)
                out(s.call('diff_versions', a=conv(args.a), b=conv(args.b)))
            elif args.cmd == 'restore':
                out(s.call('restore_version', v=args.v))
                s.save()
            elif args.cmd in ('undo', 'redo'):
                out({'hinweis': 'Undo/Redo gilt innerhalb einer Sitzung (Web-Oberfläche). Hier: Versionen wiederherstellen.'})
            elif args.cmd == 'summary':
                out(s.call('summary'))
            elif args.cmd == 'tool':
                out(s.call(args.name, **json.loads(args.args)))
                s.save()
    except (ToolError, KeyError, ValueError) as e:
        print('Fehler:', e, file=sys.stderr)
        return 2
    return 0


def make(lib, args):
    """Ein Befehl: Projekt anlegen, Clips (mit Person) und Vorlage einlesen, Tonspur der Vorlage als Song, Schnitte und
    Stil aus der Vorlage, KI-Edit mit Prüfung, Export."""
    import subprocess
    import time
    from .ai.agent import EditAgent
    from .media import probe, ref_size, ref_fps, extract_audio
    from .render import export, export_settings
    t0 = time.time()
    log = lambda m: print('…', m, file=sys.stderr)
    refs = args.ref or []
    ref_path = os.path.abspath(refs[0]) if refs else None
    if len(refs) > 1:                                                # lange Vorlage in Teilen: verbinden
        from .media import join_videos
        os.makedirs(os.path.join(lib.root, 'vorlagen'), exist_ok=True)
        ref_path = join_videos(refs, os.path.join(lib.root, 'vorlagen', 'vorlage_%d_teile_%s.mp4' % (len(refs), time.strftime('%Y%m%d%H%M%S'))))
        log('Vorlage aus %d Teilen verbunden' % len(refs))
    ref_info = probe(ref_path) if ref_path else None
    fps = args.fps
    if not fps:
        fps = ref_fps(ref_info)
    args.fps = fps
    if args.size:
        W, H = (int(v) for v in args.size.lower().split('x'))
    elif ref_info:
        W, H = ref_size(ref_info)
    else:
        W, H = 1080, 1920
    s = Session.new(lib, args.name or os.path.splitext(os.path.basename(args.out))[0], W, H, args.fps)
    for f in args.clips:
        s.call('import_media', path=os.path.abspath(f), person=args.person)
    ref = s.call('import_media', path=ref_path)['media'] if ref_path else None
    duration = args.duration
    if ref_path and not duration and not getattr(args, 'keep_end', False):
        from .media import end_card
        ec = end_card(ref_path, ref_info)
        if ec:
            duration = ec
            log('Endkarte der Vorlage ab %.2f s weggelassen (fremdes Logo/Abspann)' % ec)
    if args.song:
        song = s.call('import_media', path=os.path.abspath(args.song))['media']
    elif ref_info and ref_info.get('has_audio'):
        wav = extract_audio(ref_path, os.path.join(s.dir, 'vorlage_ton.wav'), duration)   # Dauer: z. B. ohne TikTok-Endkarte
        song = s.call('import_media', path=wav)['media']
        duration = duration or ref_info.get('duration')
    else:
        raise ValueError('Kein Song: --song angeben oder eine Vorlage mit Ton')
    s.save()
    ag = EditAgent(s, log=log)
    res = ag.create(args.prompt, song=song, reference=ref, duration=duration, seed=args.seed, check=not args.no_check,
                    quality='ki' if args.ki else None, ref_cuts=bool(ref and not args.song), transfer=bool(ref))
    s.save()
    if ref and not getattr(args, 'no_calibrate', False):              # Abgleich: Helligkeit/Unschärfe je Szene nachstellen
        from .calibrate import calibrate
        cal = calibrate(s, rounds=1, verify=False, log=log)
        log('Abgleich: %d Szenen Helligkeit, %d Szenen Unschärfe nachgestellt' % (len(cal['changes']['darken']), len(cal['changes']['blur'])))
        s.save()
    es = export_settings(s.p, resolution=args.res, fps=args.fps, container='mov' if args.out.lower().endswith('.mov') else 'mp4')
    last = [0]

    def prog(d, t, eta):
        pc = int(100 * d / max(t, 1))
        if pc >= last[0] + 20:
            last[0] = pc
            log('Export %d %%' % pc)
    rep = export(s.p, args.out, es, progress=prog, project_dir=s.dir)
    result = {'project': s.p['id'], 'out': rep['path'], 'size': '%dx%d' % (rep['width'], rep['height']), 'duration': rep['duration'],
              'version': res.get('version'), 'qa': (res.get('qa') or {}).get('score')}
    tf = os.path.join(s.dir, 'transfer.json')
    if ref_path and os.path.exists(tf) and not getattr(args, 'no_compare', False):
        from .ai.compare import compare, summary_de
        with open(tf, encoding='utf-8') as fh:
            prof = json.load(fh)
        cmp = compare(ref_path, rep['path'], prof['bounds'][1:-1], duration=prof['n'] / float(prof['fps']),
                      image=os.path.splitext(rep['path'])[0] + '_vergleich.jpg')
        log('Vergleich mit der Vorlage: ' + summary_de(cmp))
        result['compare'] = {k: v for k, v in cmp.items() if k != 'cuts'}
    if ref_path and os.path.exists(tf) and not getattr(args, 'no_verify', False):
        try:                                           # Render-Prüfung: Effekte sichtbar und an der richtigen Stelle?
            vr = s.call('verify_edit', fix=True, rounds=1, path=rep['path'])
            log(vr['text'].split('\n')[0])
            if vr['fixes']:
                s.save()
                log('Korrekturen übernommen (%d), Export neu' % len(vr['fixes']))
                rep = export(s.p, args.out, es, progress=prog, project_dir=s.dir)
            pfile = os.path.splitext(rep['path'])[0] + '_pruefung.txt'
            with open(pfile, 'w', encoding='utf-8') as fh:
                fh.write(vr['text'] + '\n')
            result['pruefung'] = {'datei': pfile, 'score': vr['score'], 'fehler': vr['errors'], 'korrekturen': len(vr['fixes'])}
        except Exception as e:
            log('Render-Prüfung nicht möglich: %s' % e)
    if os.path.exists(tf):
        try:
            bp = s.call('blueprint')
            bfile = os.path.splitext(rep['path'])[0] + '_bauplan.txt'
            with open(bfile, 'w', encoding='utf-8') as fh:
                fh.write(bp['text'] + '\n')
            result['bauplan'] = bfile
        except Exception as e:                         # Bauplan ist eine Zugabe: Export bleibt gültig
            log('Bauplan nicht erstellt: %s' % e)
    result['seconds'] = round(time.time() - t0, 1)
    return result


if __name__ == '__main__':
    sys.exit(main())
