#!/bin/bash
cd /media/ucla/work/ntof_pass2/holistic5/cables
S=vs_cab_sig_A,vs_cab_sig_B,vs_cab_sig_C,vs_cab_sig_D,vs_cab_sig_east; TP=plastic1_taper,plastic1_neck,plastic2_taper,plastic2_neck; TE=arm_early_plastic; RI=cab_rib,vs_cab_rib; FAR=vs_cab_sig_patch,vs_cab_sig_rack,cab_rack_coil,cab_colw,vs_cab_sig_north
case $1 in
a) ./gam.sh wrap_3He 250000 601 3he wall_wrap; ./gam.sh sig_none 200000 602 none $S; ./gam.sh wrap_B4C 120000 603 b4c wall_wrap; ./gam.sh far_3He 200000 612 3he $FAR;;
b) ./gam.sh tap_3He 200000 604 3he $TP; ./gam.sh rib_3He 300000 605 3he $RI; ./gam.sh wrap_none 200000 606 none wall_wrap;;
c) ./gam.sh sig_3He 300000 607 3he $S; ./gam.sh tap_none 150000 608 none $TE; ./gam.sh rib_none 200000 609 none $RI; ./gam.sh card_3He 100000 610 3he mx17_m1,infn_board Fe;;
esac
