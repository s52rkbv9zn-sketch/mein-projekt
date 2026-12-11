#!/bin/bash
# checks15.sh NAME : alle Selbstprüfungen für out/NAME.mp4 -> chk_NAME/
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
REF=/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov
cd $S/v15; N=$1; O=chk_$N; mkdir -p $O
V14=$S/v14/out/felix_bw_v14.mp4
cp s_$N.npy l_$N.npy ../v13/ 2>/dev/null
(cd ../v13 && python3 ../v12/report12.py ref v14 $N) > $O/report12.txt
python3 pullicheck.py out/$N.mp4 out/${N}_p2_pm.npz 0 --full --cmp $V14 > $O/pulli.txt
python3 ../v11/trans14.py $S/felixedit/vorlage_clean.mp4 out/$N.mp4 $O/tr --only 2,3,9,10,11 --h 240 > /dev/null
python3 - <<PY
import cv2, numpy as np, subprocess
def grab(p, t, w=760):
    b = subprocess.run(['ffmpeg','-v','error','-ss',str(t),'-i',p,'-frames:v','1','-vf','scale=%d:-2'%w,'-f','rawvideo','-pix_fmt','bgr24','-'],capture_output=True).stdout
    h = len(b)//(w*3); return np.frombuffer(b,np.uint8).reshape(h,w,3)
ref='$S/felixedit/vorlage_clean.mp4'
rows=[]
for t in (0.0, 0.25, 5.3):
    a=grab(ref,t); b=grab('out/$N.mp4',t); h=min(a.shape[0],b.shape[0])
    r=np.hstack([a[:h],b[:h]]); cv2.putText(r,'%.2f s  Vorlage | v15'%t,(10,30),0,0.9,(0,255,0),2); rows.append(r)
cv2.imwrite('$O/stills.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
for nm, ts in (('glitzer1', [4.36,4.45,4.55,4.65,4.80,4.95]), ('glitzer2', [9.52,9.58,9.65,9.72,9.78,9.84])):
    rows=[]
    for p in (ref, 'out/$N.mp4'):
        ims=[grab(p,t,420) for t in ts]; h=min(i.shape[0] for i in ims)
        rows.append(np.hstack([cv2.putText(i[:h].copy(),'%.2f'%t,(5,22),0,0.6,(0,255,0),1) for i,t in zip(ims,ts)]))
    cv2.imwrite('$O/%s.jpg'%nm, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
PY
python3 ../v14/tools/facestats.py 100-118,205-222,350-366 $V14 out/$N.mp4 > $O/face.txt 2>/dev/null
md5sum $V14 ../v13/out/felix_bw_v13.mp4 ../v12/out/felix_bw_v12.mp4 ../v11/out/felix_bw_v11.mp4 ../v10/out/felix_bw_v10.mp4 2>/dev/null > $O/md5.txt
echo fertig > $O/done
