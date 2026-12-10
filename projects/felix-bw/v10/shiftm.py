import sys, subprocess, numpy as np, cv2
p, t0, t1, cr = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
w,h = [int(x) for x in subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','csv=p=0',p],capture_output=True,text=True).stdout.strip().split(',')]
cw = int(w*(1-cr))//2*2
ow = 640; oh = int(round(h*ow/cw/2))*2
raw = subprocess.run(['ffmpeg','-v','error','-ss',str(t0),'-i',p,'-t',str(t1-t0),'-vf',f'crop={cw}:{h}:0:0,scale={ow}:{oh}','-f','rawvideo','-pix_fmt','gray','-'],capture_output=True).stdout
F = np.frombuffer(raw,np.uint8).reshape(-1,oh,ow).astype(np.float32)
win = cv2.createHanningWindow((ow,oh),cv2.CV_32F)
sc = 1672/ow
out=[]
for i in range(1,len(F)):
    (dx,dy),r = cv2.phaseCorrelate(F[i-1],F[i],win)
    out.append((t0+i/60, dx*sc, dy*sc, r))
a=np.array(out)
m = np.hypot(a[:,1],a[:,2])
print('median |shift| px(1672-scale): %.2f  mean %.2f  p75 %.2f  frac>1.5px %.2f'%(np.median(m),m.mean(),np.percentile(m,75),(m>1.5).mean()))
for r in a[::6]: print('%.2f %6.2f %6.2f %.2f'%tuple(r))
