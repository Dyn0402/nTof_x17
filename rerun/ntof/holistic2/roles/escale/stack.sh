cd /home/dylan/PycharmProjects/nTof_x17; export WORK_DATA=/media/ucla/work X17_W_STRIP=35.1 X17_G4_W_MESH=35.1 PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1; E=/media/ucla/work/ntof_pass2/holistic2/escale; P=.venv/bin/python
for v in old new; do [ $v = old ] && S=/media/ucla/work/ntof_pass2/ana/slim || S=/media/ucla/work/ntof_pass1/context_r2/slim
export X17_SCINT_OUT=$E/stack/$v; $P -m ntof_scint_stack.extract --src /media/ucla/work/ntof_pass2/ana/stage3_pass1 --slim $S --runs run_110,run_114 --jobs 2 && $P -m ntof_scint_stack.ana --arms ACD --jobs 2; done; echo STACKDONE
