#!/bin/bash
# tpenv.sh NAME T0 T1 [ENV=...] : ein Teststück mit Zusatz-Umgebung
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
REF=/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov
cd $S/v17; N=$1; T0=$2; T1=$3; shift 3
env FOLLOW_REF=$S/v16/c_refraw.npz SRC16_DIR=$S/felixedit/clips120_v16 POST_CL=$S/v15/f4.npz STAREDIT_RVM=$S/models_rvm/rvm_resnet50_fp32.onnx HOT_REF=$S/v16/s_a3.npy "$@" python3 /home/user/mein-projekt/projects/felix-bw/render_v17.py $S/staredit_lib/projects/paa463625 $S/felixedit/clips120_v4/faces.json out/$N.mp4 --cache $S/v16/cache --ref-curve $S/felixedit/vorlage_clean.mp4 --ref-orig $REF --t0 $T0 --t1 $T1 > $N.log 2>&1
