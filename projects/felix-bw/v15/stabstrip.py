"""stabstrip.py A.mp4 B.mp4 T0 T1 OUT.jpg : Bilder 20 fps nebeneinander (A oben, B unten), verkleinert, mit Gitter (Lage der Lichter prüfen)"""
import sys, subprocess, numpy as np, cv2
def frames(p, t0, t1, w=300):
    b = subprocess.run(['ffmpeg','-v','error','-ss',str(t0),'-t',str(t1-t0),'-i',p,'-vf','fps=20,scale=%d:-2'%w,'-f','rawvideo','-pix_fmt','gray','-'],capture_output=True).stdout
    h = int(round(w*1080/1672/2))*2; n=len(b)//(w*h); return np.frombuffer(b[:n*w*h],np.uint8).reshape(n,h,w)
A=frames(sys.argv[1],float(sys.argv[3]),float(sys.argv[4])); B=frames(sys.argv[2],float(sys.argv[3]),float(sys.argv[4]))
n=min(len(A),len(B),10)
def grid(im):
    im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
    for x in range(0,im.shape[1],50): im[:,x]=(0,90,0)
    for y in range(0,im.shape[0],50): im[y,:]=(0,90,0)
    return im
cv2.imwrite(sys.argv[5], np.vstack([np.hstack([grid(f) for f in A[:n]]), np.hstack([grid(f) for f in B[:n]])]))
