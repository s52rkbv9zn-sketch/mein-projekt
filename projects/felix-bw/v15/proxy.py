"""proxy.py RENDER.py MODE OUT.mp4 [T0 T1]: schnelles Teilbild je Bild (ohne Effekte) zum Messen der Unruhe-Quellen.
MODE: felix (nur Felix), felixbg (Felix + Licht), bg (nur Licht), felix_freeze (Kamera fest)"""
import sys, os, importlib.util, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/user/mein-projekt/projects/felix-bw')
S = '/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad'
os.environ.setdefault('STAREDIT_RVM', S + '/models_rvm/rvm_resnet50_fp32.onnx')
rp, mode, outp = sys.argv[1:4]
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; t1 = float(sys.argv[5]) if len(sys.argv) > 5 else 613 / 60
spec = importlib.util.spec_from_file_location('rr', rp); R = importlib.util.module_from_spec(spec)
sys.argv = [sys.argv[0]]; spec.loader.exec_module(R)
shots = R.load_shots(S + '/staredit_lib/projects/paa463625', S + '/felixedit/clips120_v4/faces.json')
Rn = R.Renderer(shots, S + '/v9/cache')
W, H = R.W, R.H
p = subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '%dx%d' % (W, H), '-r', '60', '-i', '-',
                      '-c:v', 'libx264', '-crf', '12', '-preset', 'fast', '-pix_fmt', 'yuv420p', outp], stdin=subprocess.PIPE)
for n in range(int(round(t0 * 60)), int(round(t1 * 60))):
    t = n / 60; k = Rn.shot_at(t); sh = shots[k]; Rn.ensure({k})
    fr, asrc, corr = sh.get_src(t)
    Cst = sh.stab.get(n) if ('stab' in mode and getattr(sh, 'stab', None)) else None
    sp = R.scene_parts(sh, t, 0.0, fr, asrc, corr, C=Cst)
    cam = R.camera(t, sh)
    if mode.endswith('freeze'):
        cam = [1.19, 0.0, 15.0, -5.0, 1.0, W / 2, H / 2]
    Mc = R.cam_matrix(cam)
    g, a = R.felix_direct(fr, asrc, corr, [(R.a3(Mc) @ R.a3(sp['M']))[:2]])
    if 'tone' in mode:
        g = 0.05 + R.sstep(R.PULLI_LO, R.PULLI_HI, g) * g
    if mode.startswith('felix'):
        o = g * a
        if mode.startswith('felixbg'):
            bg = cv2.warpAffine(sp['bg'], Mc, (W, H), flags=cv2.INTER_LINEAR)
            o = bg * (1 - a) + g * a
    else:
        o = cv2.warpAffine(sp['bg'] + (sp['fo'] if sp['fo'] is not None else 0), Mc, (W, H), flags=cv2.INTER_LINEAR)
    p.stdin.write((np.clip(o, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
p.stdin.close(); p.wait()
