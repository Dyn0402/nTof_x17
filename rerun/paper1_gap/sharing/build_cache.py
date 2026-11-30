#!/usr/bin/env python3
"""build_cache.py <manifest key> <mirror root> <work> -- the near-vertical and inclined waveform caches of one pass-1 row,
built from an EOS mirror (mirror_row.py) the way ../build_incl.py builds them for the golden rows: rerun/inputs.py stages
the rr1 decode and the M3 v2 rays, the reference is the M3 rays through the pass-1 alignment, s4_stacks.build() reads the
windows.  -> <work>/out/<key>/{headon,incl}.pkl.  The row is registered in qa_config from the manifest, as stage_job does."""
import os
import pickle
import shutil
import sys

key, mirror, work = sys.argv[1], sys.argv[2], sys.argv[3]
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
os.environ['X17_BENCH_ROOT'] = os.path.join(work, 'bench')
os.environ['X17_ANALYSIS_ROOT'] = os.path.join(work, 'Analysis')
sys.path[:0] = [REPO, os.path.join(REPO, 'rerun'), os.path.join(REPO, 'rerun', 'calib', 's4')]
import inputs  # noqa: E402

inputs.AUDIT_DIR = mirror + inputs.AUDIT_DIR
row = dict(inputs.row_for(key))
row['eos_run_dir'] = mirror + row['eos_run_dir']
# the stager lists the hits directory of the generation even when the hits are not staged: give it an empty one
os.makedirs(os.path.join(row['eos_run_dir'], row['subrun'], 'combined_hits_root_rr1_cm0'), exist_ok=True)
rec = inputs.stage(row, os.environ['X17_BENCH_ROOT'], 'rr1', ('run_config', 'm3', 'decoded'))
print('staged', {k: len(v) for k, v in rec['files'].items()}, flush=True)

import s4_stacks  # noqa: E402
import qa_config  # noqa: E402
import cosmic_micro_tpc_analysis as cm  # noqa: E402
qa_config.setup_paths()
if key not in qa_config.RUNS:
    qa_config.RUNS[key] = qa_config._Config(key, row['run'], row['subrun'], feus=[int(row['feu_x']), int(row['feu_y'])],
                                            det_z=float(row['det_z']), det_name=row['det'], zero_suppressed=False,
                                            base_path=f"{qa_config.DESKTOP_BENCH_ROOT}/{row['tree']}/")
cfg = qa_config.RUNS[key]
ali = (f"{mirror}/eos/experiment/ntof/data/x17/cosmic_bench/Analysis_pass1/{row['run']}/{row['subrun']}/"
       f"{row['det']}/wft/alignment/alignment.json")
best = cm.load_alignment(ali)
head, incl = s4_stacks.build(cfg, best)
out = os.path.join(work, 'out', key)
os.makedirs(out, exist_ok=True)
for name, ev in (('headon', head), ('incl', incl)):
    pickle.dump(ev, open(os.path.join(out, f'{name}.pkl'), 'wb'), protocol=4)
print(f'{key}: {len(head)} near-vertical, {len(incl)} inclined events -> {out}', flush=True)
shutil.rmtree(os.path.join(work, 'bench'), ignore_errors=True)     # the staged waveforms are a copy of the mirror
