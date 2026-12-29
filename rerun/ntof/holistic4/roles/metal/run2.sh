#!/bin/bash
# run2.sh S1|S3 : second 3He run, with capture points, then cascades from these points
D=/media/ucla/work/ntof_pass2/holistic4/metal; cd $D
if [ $1 = S3 ]; then ./g4p.sh S3_3He_77500 400000 77501 .001 2 3he $D/model/S3_3He.txt; ./gam.sh p_post_3He 150000 5601 3he $D/model/S3_3He.txt @$D/sim/S3_3He_77500.pts:xfe3
else ./g4p.sh S1_3He_77600 400000 77601 .001 2 3he $D/model/S1_3He.txt; ./gam.sh p_cham_3He 100000 5602 3he $D/model/S1_3He.txt @$D/sim/S1_3He_77600.pts:pf_chamber,pf_joint_top,pf_window; ./gam.sh p_screw_3He 60000 5603 3he $D/model/S1_3He.txt @$D/sim/S1_3He_77600.pts:xfe1; ./gam.sh p_col_3He 100000 5604 3he $D/model/S1_3He.txt @$D/sim/S1_3He_77600.pts:photo_col; fi
