"""strip.py REF EDIT OUT.jpg t1,t2,... [--h 220]: Vorlage oben (ohne rechte 20 %), Edit unten"""
import sys, subprocess, numpy as np, cv2
ref, ed, out, ts = sys.argv[1:5]; H = int(sys.argv[5]) if len(sys.argv) > 5 else 220; OFF = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
def grab(path, t, crop):
    raw = subprocess.run(['ffmpeg','-v','error','-ss','%.4f'%t,'-i',path,'-frames:v','1','-f','image2pipe','-vcodec','png','-'],capture_output=True).stdout
    im = cv2.imdecode(np.frombuffer(raw,np.uint8), 1)
    if crop: im = im[:, :int(im.shape[1]*0.8)]
    return cv2.resize(im, (int(im.shape[1]*H/im.shape[0]), H), interpolation=cv2.INTER_AREA)
rows=[[],[]]
for t in [float(x) for x in ts.split(',')]:
    a = grab(ref, t, True); b = grab(ed, t - OFF, False); b = cv2.resize(b, (a.shape[1], H))
    cv2.putText(a, '%.2f'%t, (5,18), 0, 0.55, (0,255,255), 1)
    rows[0].append(a); rows[1].append(b)
cv2.imwrite(out, np.vstack([np.hstack(rows[0]), np.hstack(rows[1])]), [cv2.IMWRITE_JPEG_QUALITY, 85])
