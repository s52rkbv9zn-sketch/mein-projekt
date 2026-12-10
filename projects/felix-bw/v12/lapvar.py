"""lapvar.py VIDEO OUT.npy [--crop-right 0.2]: Laplace-Varianten je Bild (940 px): roh, nach Gauss 1.0, bei 470 px, Gesicht-unabhängig"""
import sys, subprocess, numpy as np, cv2
v, o = sys.argv[1], sys.argv[2]; cr = float(sys.argv[4]) if len(sys.argv) > 4 else 0
pr = subprocess.run(['ffprobe','-v','error','-select_streams','v','-show_entries','stream=width,height','-of','csv=p=0',v],capture_output=True,text=True).stdout.strip().split(',')
w, h = int(pr[0]), int(pr[1]); vf='fps=60'
if cr: cw=int(w*(1-cr))//2*2; vf+=',crop=%d:%d:0:0'%(cw,h); w=cw
p = subprocess.Popen(['ffmpeg','-v','error','-i',v,'-vf',vf+',format=gray','-f','rawvideo','-'],stdout=subprocess.PIPE)
rows=[]; h9=int(round(h*940/w))
while True:
    b=p.stdout.read(w*h)
    if len(b)<w*h: break
    g=np.frombuffer(b,np.uint8).reshape(h,w)
    g9=cv2.resize(g,(940,h9),interpolation=cv2.INTER_AREA)
    gl=cv2.resize(g,(940,h9),interpolation=cv2.INTER_LINEAR)
    g4=cv2.resize(g,(470,h9//2),interpolation=cv2.INTER_AREA)
    f=g9.astype(np.float32)
    rows.append((cv2.Laplacian(g9,cv2.CV_64F).var(), cv2.Laplacian(cv2.GaussianBlur(f,(0,0),1.0),cv2.CV_32F).var(),
                 cv2.Laplacian(g4,cv2.CV_64F).var(), cv2.Laplacian(gl,cv2.CV_64F).var(), cv2.Laplacian(cv2.medianBlur(g9,3),cv2.CV_64F).var()))
np.save(o,np.array(rows))
