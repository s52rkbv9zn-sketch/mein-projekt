#!/bin/bash
cd /tmp/claude-0/-home-user-mein-projekt/76d9ce0a-98dc-58e6-a780-8724a9822ba8/scratchpad/v15
CL=$PWD/cl1.npz
./tpiece.sh q_intro 0.0 0.55 CL_FILE=$CL > q_intro.log 2>&1 &
./tpiece.sh q_g 4.30 5.18 CL_FILE=$CL > q_g.log 2>&1 &
./tpiece.sh q_fl 8.80 9.30 CL_FILE=$CL > q_fl.log 2>&1 &
./tpiece.sh q_calm 1.30 2.40 CL_FILE=$CL > q_calm.log 2>&1 &
wait
echo FERTIG > pieces2.done
