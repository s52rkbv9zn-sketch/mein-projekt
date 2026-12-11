#!/bin/bash
# runfull.sh NAME [ENV=...]: ganzer v14-Lauf + Messung (m_NAME.npz, s_NAME.npy, l_NAME.npy)
S=${S:-/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad}
REF=${REF:-/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov}
cd $S/v14
N=$1; shift
env "$@" STAREDIT_RVM=$S/models_rvm/rvm_resnet50_fp32.onnx python3 /home/user/mein-projekt/projects/felix-bw/render_v14.py $S/staredit_lib/projects/paa463625 $S/felixedit/clips120_v4/faces.json out/$N.mp4 --cache $S/v9/cache --ref-curve $S/felixedit/vorlage_clean.mp4 --ref-orig $REF --audio $S/v9/out/felix_bw_v9.mp4 > $N.log 2>&1
python3 ../v13/motion.py out/$N.mp4 m_$N.npz 2>/dev/null
python3 ../v13/stats.py out/$N.mp4 s_$N.npy 2>/dev/null; python3 ../v13/lapvar.py out/$N.mp4 l_$N.npy 2>/dev/null
echo "MESS fertig" >> $N.log
