#!/bin/bash
# checks16.sh NAME : Selbstprüfungen für out/NAME.mp4 -> chk_NAME/
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
cd $S/v16; N=$1; O=chk_$N; mkdir -p $O
V15=$S/v15/out/felix_bw_v15.mp4
cp rep_$N.txt $O/report.txt 2>/dev/null
python3 ../v15/pullicheck.py out/$N.mp4 out/${N}_p2_pm.npz 0 --full --cmp $V15 > $O/pulli.txt
python3 ../v11/trans14.py $S/felixedit/vorlage_clean.mp4 out/$N.mp4 $O/tr --only 2,3,4,10,11,12 --h 200 > /dev/null
python3 - <<PY
import cv2, numpy as np, subprocess
def grab(p, t, w=620, crop=0.0):
    vf = ('crop=iw*%.2f:ih:0:0,' % (1 - crop) if crop else '') + 'scale=%d:-2' % w
    b = subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',p,'-frames:v','1','-vf',vf,'-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout
    h = len(b)//(w*3); return np.frombuffer(b,np.uint8).reshape(h,w,3)
ref='$S/felixedit/vorlage_clean.mp4'
rows=[]
for t in (0.0, 0.25, 5.3, 6.0):
    a=grab(ref,t,crop=0.2); b=grab('$V15',t); c=grab('out/$N.mp4',t); h=min(a.shape[0],b.shape[0],c.shape[0])
    r=np.hstack([a[:h],b[:h],c[:h]]); cv2.putText(r,'%.2f s  Vorlage | v15 | v16'%t,(10,30),0,0.8,(0,255,0),2); rows.append(r)
cv2.imwrite('$O/stills.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
PY
python3 facestats16.py 205-222,470-488,510-528 $V15 out/$N.mp4 > $O/face.txt 2>/dev/null
python3 - > $O/audio.txt <<PY
import subprocess, hashlib
for p in ('$V15', 'out/$N.mp4'):
    b = subprocess.run(['ffmpeg','-v','error','-i',p,'-map','0:a','-f','s16le','-'],capture_output=True).stdout
    print(p.split('/')[-1], len(b), hashlib.md5(b).hexdigest())
PY
md5sum $V15 $S/v14/out/felix_bw_v14.mp4 ../v13/out/felix_bw_v13.mp4 ../v12/out/felix_bw_v12.mp4 ../v11/out/felix_bw_v11.mp4 ../v10/out/felix_bw_v10.mp4 2>/dev/null > $O/md5.txt
echo fertig > $O/done
