#!/bin/bash
cd /tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad/v15
./tpiece.sh q_calm_g2 1.30 2.40 CL_FILE=$PWD/cl_g2.npz > q_calm_g2.log 2>&1 &
./tpiece.sh q_calm_g3 1.30 2.40 CL_FILE=$PWD/cl_g3.npz > q_calm_g3.log 2>&1 &
./tpiece.sh q_fl1 8.85 9.20 CL_FILE=$PWD/cl1.npz > q_fl1.log 2>&1 &
./tpiece.sh q_fl2 9.85 10.21 CL_FILE=$PWD/cl1.npz > q_fl2.log 2>&1 &
wait
echo FERTIG > pieces3.done
