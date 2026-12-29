#!/bin/bash
# gam_all.sh <a|b>: iron cascades from the added and retagged volumes, 3He and no-target rooms
D=/media/ucla/work/ntof_pass2/holistic4/metal; cd $D
if [ $1 = a ]; then
 ./gam.sh g_post_3He 100000 5501 3he $D/model/S3_3He.txt xfe3
 ./gam.sh g_cham_3He 60000 5502 3he $D/model/S1_3He.txt pf_chamber,pf_joint_top,pf_window
 ./gam.sh g_col_3He 60000 5505 3he $D/model/S1_3He.txt photo_col
else
 ./gam.sh g_post_none 100000 5503 none $D/model/S3_none.txt xfe3
 ./gam.sh g_screw_3He 60000 5504 3he $D/model/S1_3He.txt xfe1
 ./gam.sh g_up_3He 60000 5506 3he $D/model/S1_3He.txt photo_pipe_up
fi
