#!/usr/bin/env bash
# EAR2 room study (nTof_x17 holistic3/room, 2026-12-27): one Geant4 job in the scratch dir, outputs to EOS with eosio (checksummed).
#   args: <tag> <nevents> <seed> <emin eV> <emax eV> <target 3he|none|b4c> <room table in model/ | none> <eos output dir> <options, '@' for spaces | none>
set -eo pipefail
TAG=$1; N=$2; SEED=$3; A=$4; B=$5; G=$6; ROOM=$7; OUT=$8; OPT=$(echo "${9:-none}" | sed 's/@/ /g; s#%L#/afs/cern.ch/work/d/dneff/git/MX17_Full_Geant_room#g'); [ "$OPT" = none ] && OPT=""
L=/afs/cern.ch/work/d/dneff/git/MX17_Full_Geant_room; EXE=$L/bin/mx17_full_sim_room_v4; EOSIO=/afs/cern.ch/user/d/dneff/bin/eosio
cd "${_CONDOR_SCRATCH_DIR:?not in a condor job}"
case $G in 3he) X="--capsule-pose -12.2,-35,-5.7,-0.082,0.097";; none) X="--slab Vac:1";; b4c) X="--slab B4C:2.5 --slab-radius 32 --slab-pos -33.2,-15,11.3";; *) echo "bad target $G"; exit 1;; esac
[ "$ROOM" = none ] || X="$X --room $L/model/$ROOM"
echo "node $(hostname) $TAG n $N seed $SEED E $A $B target $G room $ROOM opt '$OPT' start $(date)"
( set +u; source $L/scripts/setup_lxplus.sh > /dev/null 2>&1
  /usr/bin/time -f "g4 user %U s wall %e s max %M kB" $EXE -t 1 -n $N -o ./$TAG -s $SEED -g ArIso9010 --neutron $L/data/Final_evaluated_flux_Phase4_EAR2.root $L/data/ear2_profile_july2021_L19.3.root --beam-offset -2.2 -1.2 --gun-start-cm -79 \
   --emin $A --emax $B $X --al-cascade --ts --ts-h --score --mechanics $L/data/geometry/ntof_mechanics_g4.csv --drift-gaps 26.7,31.4,27.7,29.1 --gas-pressure-torr 720.8 $OPT > $TAG.log 2>&1 ) || { echo "Geant4 failed"; tail -40 $TAG.log; exit 1; }
grep -q "Run Summary (score): events $N " $TAG.log || { echo "wrong or missing Run Summary"; tail -40 $TAG.log; exit 1; }
gzip -9 ${TAG}_tally.csv
for f in ${TAG}_tally.csv.gz ${TAG}_flu.csv ${TAG}_clu.root; do $EOSIO out $f $OUT/$f; done
grep "g4 user\|Run Summary\|RoomBuilder\|LONG EVENT\|wrap-mm\|mechanics: placed" $TAG.log | cut -c1-300 || true
rm -f $TAG.log ${TAG}_*; echo "job done $(date)"
