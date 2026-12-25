cd /media/ucla/work/ntof_pass2/holistic/calo; P=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python

$P reduce_sim.py pose1225_b12_moved 'job000_' b12m
$P reduce_sim.py pose1225_cap_moved 'job00[0-7]_' capm
$P reduce_sim.py b12_cfrp_ear2_g3163d6b_m2 'job000_' b12d
$P reduce_sim.py neutrons_thermal_ear2_g3163d6b 'job0[0-7][0-9]_' lib
$P reduce_sim.py pose1225_cap_moved 'job0' capm
