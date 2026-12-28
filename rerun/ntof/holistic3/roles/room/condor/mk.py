"""mk.py <name> <flavour> <max at once> < job lines 'tag n seed emin emax target room opt'  -> <name>.sub (own log directory)"""
import sys
n,fl,mx=sys.argv[1:4]; J=[l.split() for l in sys.stdin if l.strip()]; assert all(len(j)==8 for j in J) and len({j[0] for j in J})==len(J)==len({j[2] for j in J})
H='/afs/cern.ch/user/d/dneff/condor/ntof/ROOM1227'
open(n+'.sub','w').write(f"""# {n}: {len(J)} jobs, EAR2 room model in Geant4 (nTof_x17 holistic3/room)
executable = {H}/run_room.sh
arguments  = $(tag) $(n) $(seed) $(emin) $(emax) $(target) $(room) /eos/experiment/ntof/data/x17/full_sim/room_1227/{n} $(opt)
output     = {H}/{n}/logs/$(tag).out
error      = {H}/{n}/logs/$(tag).err
log        = {H}/{n}/logs/{n}.log
+JobFlavour = "{fl}"
request_cpus = 1
request_memory = 2800
max_materialize = {mx}
requirements = (OpSysAndVer =?= "AlmaLinux9")
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
queue tag,n,seed,emin,emax,target,room,opt from (
"""+'\n'.join('  '+' '.join(j) for j in J)+'\n)\n'); print(n,len(J),'jobs',sum(float(j[1]) for j in J),'neutrons')
