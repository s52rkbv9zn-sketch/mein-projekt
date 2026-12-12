#!/bin/bash
# runpar17.sh NAME [ENV=...]: ganzer v17-Lauf in 4 Teilen, zusammengesetzt + Ton + Messung (curves/report16)
S=/tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad
REF=/root/.claude/uploads/76d9ce0a-98dc-58e6-a780-8724a9822ba8/4494a0b0-ScreenRecording_12-08-2026_00-25-37_1.mov
cd $S/v17
N=$1; shift
B="0 2.53333 5.18333 7.71667 10.21667"
i=0; prev=""
for b in $B; do
  if [ -n "$prev" ]; then
    PD=""; [ $i -eq 2 ] && PD="PULLI_DUMP=$PWD/out/${N}_p2_pm.npz"
    env FOLLOW_REF=$S/v16/c_refraw.npz SRC16_DIR=$S/felixedit/clips120_v16 POST_CL=$S/v15/f4.npz HOT_REF=$S/v16/s_a3.npy "$@" $PD STAREDIT_RVM=$S/models_rvm/rvm_resnet50_fp32.onnx python3 /home/user/mein-projekt/projects/felix-bw/render_v17.py $S/staredit_lib/projects/paa463625 $S/felixedit/clips120_v4/faces.json out/${N}_p$i.mp4 --cache $S/v16/cache --ref-curve $S/felixedit/vorlage_clean.mp4 --ref-orig $REF --t0 $prev --t1 $b > ${N}_p$i.log 2>&1 &
    i=$((i+1))
  fi
  prev=$b
done
wait
printf "file 'out/${N}_p%d.mp4'\n" 0 1 2 3 > ${N}_list.txt
ffmpeg -y -v error -f concat -safe 0 -i ${N}_list.txt -i $S/v9/out/felix_bw_v9.mp4 -map 0:v -map 1:a -c:v copy -c:a aac -b:a 256k -movflags +faststart out/$N.mp4
ffprobe -v error -count_frames -select_streams v -show_entries stream=nb_read_frames -of csv=p=0 out/$N.mp4 > ${N}_frames.txt
python3 ../v16/curves.py out/$N.mp4 c_$N.npz > /dev/null
python3 ../v16/report16.py c_$N.npz ../v16/c_refraw.npz > rep_$N.txt
python3 ../v13/stats.py out/$N.mp4 s_$N.npy 2>/dev/null
python3 ../v13/motion.py out/$N.mp4 m_${N}_c.npz --crop-right 0.2 2>/dev/null; python3 ../v15/kpi15.py m_${N}_c.npz > kpi_${N}.txt 2>&1
echo "MESS fertig" >> ${N}.log
