#!/bin/bash
# checks17.sh NAME : Selbstprüfungen für out/NAME.mp4 (v17) gegen v16 -> chk_NAME/
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
D=/home/user/mein-projekt/projects/felix-bw
cd $S/v17; N=$1; O=chk_$N; mkdir -p $O
V16=$S/v16/out/felix_bw_v16.mp4
cp rep_$N.txt $O/report.txt 2>/dev/null
python3 $D/v17/vs16.py c_$N.npz s_$N.npy $S/v16/c_a3.npz $S/v16/s_a3.npy $D/v16/c_refraw.npz > $O/vs16.txt
python3 $D/v15/pullicheck.py out/$N.mp4 out/${N}_p2_pm.npz 0 --full --cmp $V16 > $O/pulli.txt 2>/dev/null
python3 $D/v17/stills17.py out/$N.mp4 $O/stills.jpg
python3 $D/v17/stills17.py out/$N.mp4 $O/stills_vs16.jpg $V16
python3 $D/v16/facestats16.py 205-222,470-488,510-528 $V16 out/$N.mp4 > $O/face.txt 2>/dev/null
python3 - > $O/audio.txt <<PY
import subprocess, hashlib
for p in ('$V16', 'out/$N.mp4'):
    b = subprocess.run(['ffmpeg','-v','error','-i',p,'-map','0:a','-f','s16le','-'],capture_output=True).stdout
    print(p.split('/')[-1], len(b), hashlib.md5(b).hexdigest())
PY
md5sum $V16 $S/v15/out/felix_bw_v15.mp4 $S/v14/out/felix_bw_v14.mp4 $S/v13/out/felix_bw_v13.mp4 $S/v12/out/felix_bw_v12.mp4 $S/v11/out/felix_bw_v11.mp4 $S/v10/out/felix_bw_v10.mp4 2>/dev/null > $O/md5.txt
echo fertig > $O/done
