"""Kommandozeile:  python -m staredit <befehl> ...   (Bibliothek: --lib ORDNER oder STAREDIT_HOME, Standard ~/StarEdit)

  new NAME [--size 1080x1920] [--fps 30]            neues Projekt
  list                                               Projekte auflisten
  import PID DATEI... [--person NAME]                Medien aufnehmen (Person = wer zu sehen ist)
  auto PID "WUNSCH" [--song MEDIA] [--ref MEDIA] [--duration S] [--no-check] [--ki]
                                                     KI baut ein komplettes Edit (Version, Prüfbericht)
  ask PID "ÄNDERUNG" [--no-check]                    KI ändert das Edit gezielt (neue Version)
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


if __name__ == '__main__':
    sys.exit(main())
