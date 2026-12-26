"""mksub.py <name> <rows...> -- write <name>.sub for run_geant2.sh.  A row: tag,n,seed,pixe,lib,vol,steps[,jobs]"""
import sys
EXE=next((a[4:] for a in sys.argv if a.startswith('exe=')),'run_geant2.sh'); WR=next((a[5:] for a in sys.argv if a.startswith('wrap=')),None); name=sys.argv[1]; D='/afs/cern.ch/user/d/dneff/condor/ntof/GEANT1226'; rows=[]; cap=next((a[4:] for a in sys.argv if a.startswith('max=')),'')
row_wrap=WR
for r in sys.argv[2:]:
    if r.startswith('wrap='): row_wrap=r[5:]
    if r.startswith(('max=','exe=','wrap=')): continue
    tag,n,seed,px,lib,vol,st,*k=r.split(','); k=int(k[0]) if k else 1
    for i in range(k): rows.append(f'  {tag}_{i:03d} {n} {int(seed)+7*i} {px} {lib} {vol} {st}'+(f' {row_wrap}' if WR else ''))
open(name+'.sub','w').write(f'''# {name}: {len(rows)} jobs, 12B decays with {EXE} (nTof_x17 holistic round 2, role geant, 2026-12-26)
executable = {D}/{EXE}
arguments  = $(tag) $(nev) $(seed) $(pixe) $(lib) $(vol) /eos/experiment/ntof/data/x17/full_sim/geant2_1226/{name} $(st){' $(wrap)' if WR else ''}
output     = {D}/{name}/logs/$(tag).out
error      = {D}/{name}/logs/$(tag).err
log        = {D}/{name}/logs/{name}.log
+JobFlavour = "workday"
request_cpus = 1
request_memory = 2500
requirements = (OpSysAndVer =?= "AlmaLinux9")
should_transfer_files = YES
when_to_transfer_output = ON_EXIT
'''+(f'max_materialize = {cap}\n' if cap else '')+'queue tag,nev,seed,pixe,lib,vol,st'+(',wrap' if WR else '')+' from (\n'+'\n'.join(rows)+'\n)\n'); print(name,len(rows))
