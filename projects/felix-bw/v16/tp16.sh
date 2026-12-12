#!/bin/bash
# tp16.sh "name t0 t1" ... : Teststücke parallel, danach evalpiece je Stück -> tp_<name>.txt
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
REF=/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov
cd $S/v16
E="FOLLOW_REF=$S/v16/c_refraw.npz SRC16_DIR=$S/felixedit/clips120_v16 POST_CL=$S/v15/f4.npz STAREDIT_RVM=$S/models_rvm/rvm_resnet50_fp32.onnx"
R="python3 /home/user/mein-projekt/projects/felix-bw/render_v16.py $S/staredit_lib/projects/paa463625 $S/felixedit/clips120_v4/faces.json"
A="--cache $S/v16/cache --ref-curve $S/felixedit/vorlage_clean.mp4 --ref-orig $REF"
for p in "$@"; do
  set -- $p
  ( env $E $R out/$1.mp4 $A --t0 $2 --t1 $3 > $1.log 2>&1; python3 $S/v16/evalpiece.py out/$1.mp4 $2 > tp_$1.txt 2>&1 ) &
done
wait
echo TP_DONE
