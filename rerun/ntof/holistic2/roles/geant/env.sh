# Geant4 + ROOT for the desktop build (/tmp/geant_build, source g4/MX17_Full_Geant); G4 options shared by all runs
source ~/Software/geant4/install/bin/geant4.sh; export LD_LIBRARY_PATH=$HOME/Software/root_6_40/lib:$LD_LIBRARY_PATH
S=/media/ucla/work/ntof_pass2/holistic2/geant; G=$S/g4/MX17_Full_Geant; EXE=/tmp/geant_build/mx17_full_sim; PY=/home/dylan/PycharmProjects/nTof_x17/.venv/bin/python
POSE="--capsule-pose -12.2,-35,-5.7,-0.082,0.097"; GEO="-g ArIso9010 --mechanics $G/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
