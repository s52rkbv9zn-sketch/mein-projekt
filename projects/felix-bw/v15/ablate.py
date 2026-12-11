"""ablate.py OUT.mp4 T0 T1 OPT,... : echtes frame() mit abgeschalteten Teilen (Unruhe-Quellen finden)
OPT: nomatch nosharp nolimit nograin nofade nohot norim nofo"""
import sys, os, importlib.util, subprocess, numpy as np
sys.path.insert(0, '/home/user/mein-projekt/projects/felix-bw')
S = '/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad'
REF = '/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov'
os.environ.setdefault('STAREDIT_RVM', S + '/models_rvm/rvm_resnet50_fp32.onnx')
outp, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
opts = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else set()
spec = importlib.util.spec_from_file_location('rr', '/home/user/mein-projekt/projects/felix-bw/render_v15.py')
R = importlib.util.module_from_spec(spec); sys.argv = [sys.argv[0]]; spec.loader.exec_module(R)
cache = S + '/v9/cache'
shots = R.load_shots(S + '/staredit_lib/projects/paa463625', S + '/felixedit/clips120_v4/faces.json')
clean = S + '/felixedit/vorlage_clean.mp4'
curve = R.ref_curve(clean, cache); qref = R.ref_quant(clean, cache); refd = R.ref_diff(clean, cache); rsharp = R.ref_sharp(REF, cache)
if 'nomatch' in opts:
    R.match_hist = lambda out, fm, qn, qprev, strength=1.0, keep=None, **k: (out, qprev)
    R.match_brightness = lambda out, *a, **k: out
if 'nosharp' in opts:
    rsharp = None; R.SH1 = R.SH2 = R.CLAR = 0.0; R.LOOK['sharp'] = 0.0
if 'nolimit' in opts:
    refd = None
if 'nograin' in opts:
    R.GRAIN = 0.0
if 'nohot' in opts:
    R.HOT240 = 0.0
if 'nolights' in opts:
    _L = R.lights
    def _l(*a, **k):
        r = list(_L(*a, **k)); r[0] = r[0] * 0; r[1] = []; r[2] = []; r[4] = 0.0; r[7] = None
        return tuple(r)
    R.lights = _l
if 'nopulli' in opts:
    R.PULLI = False
if 'nosmoke' in opts:
    R.SMOKE_A[:] = R.SMOKE_A.mean(); R.SMOKE_B[:] = R.SMOKE_B.mean()
if 'nostab' in opts:
    R.STAB = 0.0
Rn = R.Renderer(shots, cache, curve, qref, refd, rsharp)
W, H = R.W, R.H
p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', '60', '-i', '-',
                      '-c:v', 'libx264', '-crf', '12', '-preset', 'fast', '-pix_fmt', 'yuv420p', outp], stdin=subprocess.PIPE)
n0, n1 = int(round(t0 * 60)), int(round(t1 * 60))
for m in range(max(0, n0 - 6), n0):
    Rn.frame(m)
for n in range(n0, n1):
    p.stdin.write(Rn.frame(n).tobytes())
p.stdin.close(); p.wait()
