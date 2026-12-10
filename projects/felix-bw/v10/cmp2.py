"""Vergleich Vorlage (oben) / Edit (unten): cmp2.py OUT REF EDIT EDIT_T0 T0 N STEP [W] [COLS]"""
import sys, subprocess, numpy as np, cv2
out, ref, edit = sys.argv[1:4]; eoff, t0 = float(sys.argv[4]), float(sys.argv[5]); n, st = int(sys.argv[6]), int(sys.argv[7])
w = int(sys.argv[8]) if len(sys.argv) > 8 else 280; cols = int(sys.argv[9]) if len(sys.argv) > 9 else 7
def grab(p, ts, n, step, w):
    pr = subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height','-of','csv=p=0',p],capture_output=True,text=True).stdout.strip().split(',')
    h = int(round(int(pr[1]) * w / int(pr[0]))) // 2 * 2
    raw = subprocess.run(['ffmpeg','-v','error','-ss','%.4f'%ts,'-i',p,'-frames:v',str(n*step),'-vf','fps=60,scale=%d:%d'%(w,h),'-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout
    F = np.frombuffer(raw[:len(raw)//(w*h*3)*w*h*3],np.uint8).reshape(-1,h,w,3)
    if len(F) == 0: F = np.zeros((1,h,w,3),np.uint8)
    return [F[min(i*step, len(F)-1)].copy() for i in range(n)]
R = grab(ref, t0, n, st, w); E = grab(edit, t0 - eoff, n, st, w)
E = [cv2.resize(e, (w, R[0].shape[0])) for e in E]
for i in range(n):
    cv2.putText(R[i], '%.3f' % (t0 + i * st / 60), (4, 14), 0, 0.42, (0, 255, 255), 1)
    m1, m2 = cv2.cvtColor(R[i], cv2.COLOR_BGR2GRAY).mean(), cv2.cvtColor(E[i], cv2.COLOR_BGR2GRAY).mean()
    cv2.putText(E[i], '%d/%d' % (m1, m2), (4, 14), 0, 0.42, (0, 255, 255), 1)
while len(R) % cols: R.append(np.zeros_like(R[0])); E.append(np.zeros_like(R[0]))
rows = []
for a in range(0, len(R), cols):
    rows.append(np.hstack(R[a:a + cols])); rows.append(np.hstack(E[a:a + cols]))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
