#!/bin/bash
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
REF=/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov
cd $S/v16
until [ -f rife.done ]; do sleep 10; done
E="FOLLOW_REF=$S/v16/c_refraw.npz SRC16_DIR=$S/felixedit/clips120_v16 POST_CL=$S/v15/f4.npz STAREDIT_RVM=$S/models_rvm/rvm_resnet50_fp32.onnx"
R="python3 /home/user/mein-projekt/projects/felix-bw/render_v16.py $S/staredit_lib/projects/paa463625 $S/felixedit/clips120_v4/faces.json"
A="--cache $S/v16/cache --ref-curve $S/felixedit/vorlage_clean.mp4 --ref-orig $REF"
env $E $R out/prep.mp4 $A --prep > prep.log 2>&1
echo PREP_DONE >> prep.log
for p in "t1 0.0 0.55" "t2 4.40 5.00" "t3 5.18 5.80" "t4 6.00 6.60"; do
  set -- $p
  env $E $R out/$1.mp4 $A --t0 $2 --t1 $3 > $1.log 2>&1 &
done
wait
echo TESTS_DONE > tests.done
